from __future__ import annotations
import hashlib
import tempfile
import unittest
from pathlib import Path
from scripts.neral_v47_full_controller_candidate.controller import GateError
from scripts.neral_v47_full_controller_candidate.run_full import resolve_manifest_path, verify_code_fingerprints

class ManifestPathTests(unittest.TestCase):
    def test_windows_and_posix_separators_resolve_same_file_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); target=root/'scripts'/'neral_v47_gpu_probe.py'
            target.parent.mkdir(); target.write_bytes(b'pinned worker source\n')
            expected=hashlib.sha256(target.read_bytes()).hexdigest()
            for raw in (r'scripts\neral_v47_gpu_probe.py','scripts/neral_v47_gpu_probe.py'):
                self.assertEqual(resolve_manifest_path(root,raw),target.resolve())
                self.assertEqual(verify_code_fingerprints(root,{raw:expected})[raw],expected)

    def test_rejects_absolute_and_parent_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for raw in (r'${NERAL_PRIVATE_PATH}',r'..\outside.py','../outside.py','/etc/passwd'):
                with self.subTest(raw=raw), self.assertRaises(GateError):
                    resolve_manifest_path(root,raw)

    def test_hash_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); target=root/'worker.py'; target.write_text('unchanged check\n',encoding='utf-8')
            with self.assertRaisesRegex(GateError,'fingerprint mismatch'):
                verify_code_fingerprints(root,{r'worker.py':'0'*64})

    def test_windows_docker_cli_exact_id_validated(self):
        from scripts.neral_v47_full_controller_candidate.run_full import local_grading_image_id
        expected='sha256:'+'a'*64
        calls=[]
        def which(name): return {'docker.exe':'${NERAL_PRIVATE_PATH}','docker':'${NERAL_PRIVATE_PATH}'}.get(name)
        def output(argv, **kwargs): calls.append((argv,kwargs)); return expected+'\n'
        self.assertEqual(local_grading_image_id(which,output,platform_name='nt'),expected)
        self.assertEqual(calls[0][0][0],'${NERAL_PRIVATE_PATH}')
        self.assertIn('python:3.11-alpine',calls[0][0])

    def test_wsl_accepts_only_host_measured_sha256_image_id(self):
        from scripts.neral_v47_full_controller_candidate.run_full import local_grading_image_id
        from unittest.mock import patch
        expected='sha256:'+'b'*64
        with patch.dict('os.environ',{'NERAL_V47_DOCKER_IMAGE_ID':expected},clear=False):
            self.assertEqual(local_grading_image_id(platform_name='posix'),expected)
        with patch.dict('os.environ',{},clear=True):
            with self.assertRaises(GateError): local_grading_image_id(platform_name='posix')
        with patch.dict('os.environ',{'NERAL_V47_DOCKER_IMAGE_ID':'not-an-image-id'},clear=True):
            with self.assertRaises(GateError): local_grading_image_id(platform_name='posix')

    def test_windows_docker_failures_remain_closed(self):
        from scripts.neral_v47_full_controller_candidate.run_full import local_grading_image_id
        expected='sha256:'+'c'*64
        self.assertEqual(local_grading_image_id(lambda name:'/usr/bin/docker' if name=='docker' else None,
            lambda argv,**kwargs:expected,platform_name='nt'),expected)
        with self.assertRaises(GateError): local_grading_image_id(lambda name:None,lambda *a,**k:'',platform_name='nt')
        with self.assertRaises(GateError): local_grading_image_id(lambda name:'/docker.exe',lambda *a,**k:'invalid',platform_name='nt')

if __name__=='__main__': unittest.main()