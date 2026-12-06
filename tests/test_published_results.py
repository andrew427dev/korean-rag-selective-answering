"""Public aggregate integrity and mutation checks."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from rag_thesis.published_results import verify

EVIDENCE=Path(__file__).resolve().parents[1]/'evidence/final-submission'
class PublishedResultsTests(unittest.TestCase):
    def test_published_tables_are_consistent(self):
        r=verify(EVIDENCE)
        self.assertGreater(r['checks'],700)
        self.assertEqual(r['agreement']['context']['agree_n'],24)
        self.assertEqual(r['agreement']['answer']['agree_n'],23)
        self.assertAlmostEqual(r['agreement']['answer']['kappa'],.9180887372013652)

    def test_changed_file_fails_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);shutil.copytree(EVIDENCE,p,dirs_exist_ok=True)
            with (p/'answer_grounding.csv').open('a') as f:f.write('\n')
            with self.assertRaisesRegex(ValueError,'digest'):verify(p)

    def test_wrong_denominator_fails_even_with_new_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);shutil.copytree(EVIDENCE,p,dirs_exist_ok=True)
            f=p/'answer_grounding.csv'
            rows=list(csv.DictReader(f.read_text().splitlines()))
            rows[0]['unsupported_per_answer']=rows[0]['unsupported_per_question']
            with f.open('w',newline='') as out:
                w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            m=json.loads((p/'manifest.json').read_text())
            m['files'][f.name]['sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
            (p/'manifest.json').write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError,'answer denominator'):verify(p)

if __name__=='__main__':unittest.main()
