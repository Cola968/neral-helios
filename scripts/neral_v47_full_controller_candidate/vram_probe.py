"""Disposable paired CUDA/SMI probe used by the CPU-only controller."""
import json
if __import__("os").environ.get("NERAL_V47_PLATFORM") == "wsl":
    from .wsl_platform import paired_sample
else:
    from .local_backend import paired_sample


def main():
    print(json.dumps(paired_sample(),sort_keys=True,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
