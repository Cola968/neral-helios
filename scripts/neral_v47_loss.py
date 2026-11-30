"""Assistant-only objective measured by shifted target tokens, without GPU imports."""
from collections import Counter

from scripts.neral_qlora_train_peft import answer_only_loss


def chunked_head_loss(hidden, targets, head, denominator, *, chunk_size=16):
    """Compute the same token CE sum with bounded frozen-head activation storage."""
    import torch
    from torch.utils.checkpoint import checkpoint

    if chunk_size<1 or hidden.ndim!=2 or targets.ndim!=1 or hidden.shape[0]!=targets.shape[0] or not len(targets):
        raise ValueError("Invalid hidden-state or Assistant target geometry")
    if any(param.requires_grad for param in head.parameters()):
        raise ValueError("Chunked projection requires the frozen Qwen language head")

    def block_sum(states, labels):
        return torch.nn.functional.cross_entropy(head(states).float(),labels,reduction="sum")

    result=0
    for start in range(0,len(targets),chunk_size):
        states=hidden[start:start+chunk_size]
        labels=targets[start:start+chunk_size]
        result+=checkpoint(block_sum,states,labels,use_reentrant=False,preserve_rng_state=False
                           ) if torch.is_grad_enabled() else block_sum(states,labels)
    return result/denominator


def offload_frozen_input_embedding(model):
    """Keep the untied lookup matrix on CPU using its original dtype."""
    embedding=model.get_input_embeddings()
    head=model.get_output_embeddings()
    if model.config.tie_word_embeddings or embedding.weight is head.weight:
        raise ValueError("The gate requires an untied input embedding")
    embedding.requires_grad_(False)
    embedding.to("cpu")
    model._neral_cpu_input_embedding=True


def decoder_inputs(base, inputs):
    if not getattr(base,"_neral_cpu_input_embedding",False):
        return inputs
    embedding=base.get_input_embeddings()
    if embedding.weight.device.type!="cpu" or embedding.weight.requires_grad:
        raise RuntimeError("The frozen CPU embedding was moved or unfrozen")
    inputs=dict(inputs)
    ids=inputs.pop("input_ids")
    # An embedding is an indexed read. Preserve the exact weight dtype and
    # transfer the small activation, while leaving the language head on CUDA.
    inputs["inputs_embeds"]=embedding(ids.to("cpu")).to(ids.device)
    return inputs


def chunked_qwen_answer_loss(model, inputs, num_items_in_batch=None):
    import torch

    inputs=dict(inputs)
    labels=inputs.pop("labels")
    inputs.pop("use_cache",None)
    inputs.pop("logits_to_keep",None)
    if labels.ndim!=2 or labels.shape[0]!=1:
        raise ValueError("Chunked loss requires batch size one")
    selected=torch.nonzero(labels[0,1:]!=-100,as_tuple=True)[0]
    if not selected.numel():
        raise ValueError("No supervised next-token labels")
    base=model.get_base_model() if hasattr(model,"get_base_model") else model
    if type(base).__name__!="Qwen3_5ForCausalLM":
        raise ValueError("The chunked text decoder path is specific to Qwen3.5")
    outputs=base.model(**decoder_inputs(base,inputs),use_cache=False)
    hidden=outputs.last_hidden_state[0].index_select(0,selected)
    target=labels[0,1:].index_select(0,selected)
    denominator=target.numel() if num_items_in_batch is None else num_items_in_batch
    return chunked_head_loss(hidden,target,base.get_output_embeddings(),denominator),outputs


class AssistantTokenWindowMixin:
    """Place before Transformers Trainer. Do not average microbatch means."""

    loss_implementation=staticmethod(answer_only_loss)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model_accepts_loss_kwargs=True

    def _get_num_items_in_batch(self,batch_samples,device):
        if self.args.world_size!=1:
            raise ValueError("V4.7 token normalization currently requires a single training process")
        if not batch_samples:
            return None
        labels=[sample["labels"] for sample in batch_samples]
        if any(lst.ndim!=2 or lst.shape[0]!=1 for lst in labels):
            raise ValueError("V4.7 requires batch size one")
        count=sum(lst[...,1:].ne(-100).sum() for lst in labels)
        if not count.item():
            raise ValueError("Empty Assistant target window")
        return count.to(device)

    def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
        loss,outputs=self.loss_implementation(model,inputs,num_items_in_batch)
        return (loss,outputs) if return_outputs else loss


def domain_validation_loss(model, domain_batches, *, implementation=answer_only_loss):
    import torch

    previous=model.training
    scores,counts=Counter(),Counter()
    model.eval()
    try:
        with torch.inference_mode():
            for domain,batch in domain_batches:
                domain_count=int(batch["labels"][...,1:].ne(-100).sum().item())
                if domain_count<1:
                    raise ValueError("Validation row has no Assistant target")
                loss,_=implementation(model,batch,1)
                scores[domain]+=float(loss.detach().cpu())
                counts[domain]+=domain_count
    finally:
        model.train(previous)
    return {domain:scores[domain]/count for domain,count in counts.items()}
