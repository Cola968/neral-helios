from __future__ import annotations
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from scripts.neral_v47_full_controller_candidate.resume_wsl import bind_resume_identity, validate_resume_order

class ResumeOrderTests(unittest.TestCase):
    def test_missing_legacy_order_hash_is_derived_only_from_checkpoint_and_pinned_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); order=[f"id-{i}" for i in range(5000)]
            order_path=root/'order.json'; order_path.write_text(json.dumps({'order':order}),encoding='utf-8')
            checkpoint=root/'checkpoint-50'; checkpoint.mkdir()
            expected={'order':order,'train_sha256':'a'*64}
            marker_identity={**expected,'order_sha256':hashlib.sha256(order_path.read_bytes()).hexdigest()}
            (checkpoint/'pause_manifest.json').write_text(json.dumps({'identity':marker_identity}),encoding='utf-8')
            bound=bind_resume_identity(expected,order_path,checkpoint)
            self.assertEqual(bound,marker_identity)
            self.assertNotIn('order_sha256',expected)
            marker_identity['order_sha256']='0'*64
            (checkpoint/'pause_manifest.json').write_text(json.dumps({'identity':marker_identity}),encoding='utf-8')
            with self.assertRaises(RuntimeError): bind_resume_identity(expected,order_path,checkpoint)

    def test_legacy_identity_is_bound_by_exact_list_and_sampler_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); order=[f"example-{i:04d}" for i in range(5000)]
            order_path=root/'order.json'; order_path.write_text(json.dumps({'order':order}),encoding='utf-8')
            checkpoint=root/'checkpoint-50'; checkpoint.mkdir()
            ids_sha=hashlib.sha256(json.dumps(order,separators=(',',':')).encode('utf-8')).hexdigest()
            (checkpoint/'sampler_state.json').write_text(json.dumps({'cursor':500,'order_sha256':ids_sha}),encoding='utf-8')
            result=validate_resume_order({'order':order},order_path,checkpoint)
            self.assertEqual(result['count'],5000)
            self.assertEqual(result['sampler_cursor'],500)
            self.assertEqual(result['order_ids_sha256'],ids_sha)

    def test_mismatched_order_or_cursor_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); order=[f"id-{i}" for i in range(5000)]
            order_path=root/'order.json'; order_path.write_text(json.dumps({'order':order}),encoding='utf-8')
            checkpoint=root/'checkpoint-50'; checkpoint.mkdir()
            digest=hashlib.sha256(json.dumps(order,separators=(',',':')).encode()).hexdigest()
            sampler=checkpoint/'sampler_state.json'
            sampler.write_text(json.dumps({'cursor':500,'order_sha256':digest}),encoding='utf-8')
            changed=order.copy(); changed[-1]='different'
            with self.assertRaises(RuntimeError): validate_resume_order({'order':changed},order_path,checkpoint)
            sampler.write_text(json.dumps({'cursor':499,'order_sha256':digest}),encoding='utf-8')
            with self.assertRaises(RuntimeError): validate_resume_order({'order':order},order_path,checkpoint)

if __name__=='__main__': unittest.main()
