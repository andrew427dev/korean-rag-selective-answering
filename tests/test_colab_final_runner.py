"""Entirely invented questions, keys, ledger entries and predictions; no study-directory lookup."""
import base64
import csv
from dataclasses import asdict, replace
from functools import partial
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock
import xml.etree.ElementTree as ET

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import ed25519, rsa
from cryptography.hazmat.primitives import serialization
from rag_thesis.colab_final_runner import frozen_ledger_tip, load_evaluation_rows, publish_analysis
from rag_thesis.colab_groups import verified_group
from rag_thesis.review_store_v24 import event_digest
import test_colab_analysis as fixture

spec = importlib.util.spec_from_file_location("synthetic_envelope",
    Path(__file__).resolve().parents[1] / "experiments/colab/envelope.py")
envelope = importlib.util.module_from_spec(spec)
spec.loader.exec_module(envelope)


def sealed_fixture(work):
    fx = fixture.ColabAnalysisTests()
    fx.setUp()
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    signer = ed25519.Ed25519PrivateKey.generate()
    name = signer.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    config = fx.basis["run_config_id"]
    genesis = head = "0" * 64
    (work / f"pin-{name}.json").write_text(json.dumps(dict(config=config,start=0,parent=genesis)))
    tasks, files, batch, queries, labels = [], [], [], {}, {}
    for i, row in enumerate(fx.rows):
        q = row.query.query_id
        queries[q] = asdict(row.query)
        labels[q] = asdict(row.original)
        for s, pred in row.predictions.items():
            # Preserve reviewed C/D predictions. Vary all four operating points outside the audit.
            if i >= 60:
                period = {"A":None,"B":5,"C":3,"D":2}[s]
                if period and i % period == 0:
                    pred = replace(pred,status="abstain",answer_text="",finish_reason=dict(judge="not_called",answer="not_called"))
                elif i % 17 == 0:
                    pred = replace(pred,status="error",answer_text="",error_type="synthetic_error")
                elif i % 7 == 0:
                    pred = replace(pred,answer_text="합성 원문")
            tasks.append(dict(query_id=q,strategy=s))
            batch.append(asdict(pred))
            if len(batch)==20:
                end = len(tasks)
                meta = dict(config=config,first=end-19,last=end,parent=head,signer=name)
                cipher = envelope.seal(key.public_key(),meta,batch)
                raw = envelope.pack(dict(cipher=base64.b64encode(cipher).decode(),sig=signer.sign(cipher).hex()))
                path = work / f"group-{end:04d}.bin"
                path.write_bytes(raw)
                files.append(path)
                head = hashlib.sha256(raw).hexdigest()
                batch = []
    verify = partial(verified_group,work,config,partial(envelope.unlock,key))
    args = dict(paths=files,verify_group=verify,tasks=tasks,config=config,
                terminal_head=head,queries=queries,labels=labels)
    return fx,args


class ColabFinalRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.fx,cls.args = sealed_fixture(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_round_trip_exports_and_numerical_identity(self):
        dest = self.root/"synthetic-summary"
        manifest = publish_analysis(self.fx.r,self.fx.parent,lambda:load_evaluation_rows(**self.args),
                                    self.fx.basis,dest,kind="synthetic",repetitions=3)
        self.assertEqual(manifest["counts"]["predictions"],4800)
        stats = json.loads((dest/"automatic.json").read_bytes())
        with (dest/"operating-points.csv").open() as f:
            points = list(csv.DictReader(f))
        self.assertEqual(len(points),4)
        for row in points:
            m = stats["point_reports"][row["strategy"]]["metrics"]
            self.assertEqual(row["data_kind"],"synthetic")
            self.assertEqual(float(row["original_char_f1"]),m["original.char_f1"]["value"])
            self.assertEqual(float(row["coverage"]),m["coverage"]["value"])
        svg = ET.parse(dest/"operating-points.svg")
        circles = svg.findall(".//{*}circle")
        self.assertEqual(len(circles),4)
        for dot, row in zip(circles,points,strict=True):
            self.assertAlmostEqual(float(dot.get("cy")),244-190*float(row["original_char_f1"]),places=2)
        human = json.loads((dest/"human.json").read_bytes())
        for s in "CD":
            m = human["strategy_metrics"][s]
            self.assertEqual(m["H_per_question"]["denominator"],60)
            self.assertEqual(m["H_per_answer"]["denominator"],human["counts"][s]["status"]["answer"])
        for filename,digest in manifest["files_sha256"].items():
            self.assertEqual(hashlib.sha256((dest/filename).read_bytes()).hexdigest(),digest)
        with self.assertRaises(FileExistsError):
            publish_analysis(self.fx.r,self.fx.parent,Mock(),self.fx.basis,dest,kind="synthetic",repetitions=1)

    def test_missing_group_and_reordered_task(self):
        for changes,error in [({"paths":self.args["paths"][:-1]},"incomplete_inputs"),
                              ({"tasks":list(reversed(self.args["tasks"]))},"signed_task_identity")]:
            with self.assertRaisesRegex(ValueError,error):
                load_evaluation_rows(**(self.args|changes))

    def test_signature_change_and_parent_change(self):
        raw = self.args["paths"][0].read_bytes()
        outer = json.loads(raw)
        outer["sig"] = "00"*64
        with self.assertRaises(InvalidSignature):
            self.args["verify_group"](envelope.pack(outer),20,"0"*64)
        with self.assertRaisesRegex(ValueError,"group_chain_changed"):
            self.args["verify_group"](raw,20,"1"*64)

    def test_wrong_terminal_after_successful_decryption(self):
        with self.assertRaisesRegex(ValueError,"terminal_chain_head_mismatch"):
            load_evaluation_rows(**(self.args|{"terminal_head":"0"*64}))

    def test_g5c_absent_never_opens_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"G5b-v24.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"both_frozen"):
                frozen_ledger_tip(path)
            self.assertFalse((path/"ledger.sqlite3").exists())

    def test_freeze_files_alone_cannot_unlock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            for gate in ("G5b","G5c"):
                (path/(gate+"-v24.json")).write_text("{}")
            db=sqlite3.connect(path/"ledger.sqlite3")
            db.executescript("CREATE TABLE exposure(uid); CREATE TABLE binding(singleton,g5a);"
                             "INSERT INTO binding VALUES(1,'method'); CREATE TABLE events(seq,uid,at,action,payload,g6,digest);")
            head="method"
            for i,phase in enumerate(("context","answer")):
                with self.assertRaisesRegex(ValueError,"both_frozen"):
                    frozen_ledger_tip(path)
                payload=dict(phase=phase,human_attestation=True,exposed=False)
                head=event_digest(head,phase,"2020","freeze",payload,None)
                db.execute("INSERT INTO events VALUES(?,?,?,?,?,?,?)",(i,phase,"2020","freeze",json.dumps(payload),None,head))
                db.commit()
            self.assertEqual(frozen_ledger_tip(path),head)
            db.execute("UPDATE events SET digest='bad' WHERE seq=1");db.commit();db.close()
            with self.assertRaisesRegex(ValueError,"chain_mismatch"):
                frozen_ledger_tip(path)

    def test_failed_postcondition_does_not_publish(self):
        dest=self.root/"unpublishable"
        def changed():
            raise ValueError("ledger_changed")
        with self.assertRaisesRegex(ValueError,"ledger_changed"):
            publish_analysis(self.fx.r,self.fx.parent,lambda:self.fx.rows,self.fx.basis,dest,
                             kind="synthetic",repetitions=1,check_unchanged=changed)
        self.assertFalse(dest.exists())
