"""실제 모델 없이 자산 검증/학교 실행 경계를 확인한다."""
from hashlib import sha1,sha256
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT=Path(__file__).resolve().parents[1]/"scripts/check_evaluator_v24.py"


class ProbeTests(unittest.TestCase):
    def module(self):
        spec=importlib.util.spec_from_file_location("probe_v24",SCRIPT)
        module=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=module
        spec.loader.exec_module(module)
        return module

    def test_public_asset_checks_lfs_or_git_blob_and_size(self):
        module=self.module()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"asset"
            path.write_bytes(b"hello")
            spec={"size":5,"lfs_sha256":sha256(b"hello").hexdigest(),"blob_id":None}
            self.assertTrue(module.verify_asset(path,spec)["official_hash_verified"])
            spec["lfs_sha256"]=None
            spec["blob_id"]=sha1(b"blob 5\0hello").hexdigest()
            self.assertTrue(module.verify_asset(path,spec)["official_hash_verified"])
            path.write_bytes(b"world")
            with self.assertRaises(ValueError):
                module.verify_asset(path,spec)

    def test_mac_command_cannot_download_or_create_output(self):
        with tempfile.TemporaryDirectory() as d:
            result=subprocess.run([sys.executable,str(SCRIPT),"--root",d,"--output","new",
                                  "--quota-limit-bytes","32212254720"],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse((Path(d)/"new").exists())
