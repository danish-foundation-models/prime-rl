"""Operational bootstrap must not change the pinned reviewer or its arguments."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

BOOTSTRAP = Path(__file__).resolve().parents[1] / 'tools/run_frozen_candidate_reviewer.py'
REVIEWER = '''import argparse,json,sqlite3
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path);p.add_argument('--model');a=p.parse_args()
a.output.mkdir(exist_ok=True)
with sqlite3.connect(a.output/'reviews.sqlite') as db:
 db.execute('CREATE TABLE IF NOT EXISTS reviews(id TEXT PRIMARY KEY)')
 db.execute('INSERT OR IGNORE INTO reviews VALUES(?)',('already-committed',));db.commit()
 print(json.dumps({'timeout':db.execute('PRAGMA busy_timeout').fetchone()[0], 'journal':db.execute('PRAGMA journal_mode').fetchone()[0], 'rows':db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0], 'model':a.model}))
with sqlite3.connect(':memory:') as other:
 assert other.execute('PRAGMA journal_mode').fetchone()[0]=='memory'
'''


class FrozenRuntimeTests(unittest.TestCase):
    def test_original_program_argv_resume_and_persistent_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);reviewer=base/'review.py';reviewer.write_text(REVIEWER)
            digest=hashlib.sha256(reviewer.read_bytes()).hexdigest();out=base/'output'
            cmd=[sys.executable,str(BOOTSTRAP),'--reviewer',str(reviewer),'--reviewer-sha256',digest,'--','--output',str(out),'--model','unchanged-model']
            first=json.loads(subprocess.check_output(cmd,text=True))
            second=json.loads(subprocess.check_output(cmd,text=True))
            self.assertEqual(first,second)
            self.assertEqual(first,{'timeout':120000,'journal':'persist','rows':1,'model':'unchanged-model'})
            self.assertTrue((out/'reviews.sqlite-journal').exists())
            self.assertEqual(hashlib.sha256(reviewer.read_bytes()).hexdigest(),digest)
            receipts=list(out.glob('sqlite-runtime-*.json'));self.assertEqual(len(receipts),1)
            self.assertEqual(json.loads(receipts[0].read_text())['reviewer_sha256'],digest)

    def test_writer_survives_reader_lock_longer_than_old_five_seconds(self):
        import sqlite3
        import time
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);reviewer=base/'review.py';reviewer.write_text(REVIEWER);out=base/'output'
            digest=hashlib.sha256(reviewer.read_bytes()).hexdigest()
            cmd=[sys.executable,str(BOOTSTRAP),'--reviewer',str(reviewer),'--reviewer-sha256',digest,'--','--output',str(out),'--model','unchanged-model']
            subprocess.check_output(cmd,text=True)
            reader=sqlite3.connect(out/'reviews.sqlite')
            reader.execute('BEGIN')
            reader.execute('SELECT COUNT(*) FROM reviews').fetchone()
            writer=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            try:
                time.sleep(6)
                self.assertIsNone(writer.poll())
                reader.rollback();reader.close()
                stdout,stderr=writer.communicate(timeout=20)
                self.assertEqual(writer.returncode,0,stderr)
                self.assertEqual(json.loads(stdout)['rows'],1)
            finally:
                reader.close()
                if writer.poll() is None:
                    writer.kill();writer.communicate()

    def test_source_hash_failure_precedes_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);reviewer=base/'review.py';reviewer.write_text(REVIEWER);out=base/'output'
            result=subprocess.run([sys.executable,str(BOOTSTRAP),'--reviewer',str(reviewer),'--reviewer-sha256','0'*64,'--','--output',str(out)],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('SHA256 mismatch',result.stderr)
            self.assertFalse(out.exists())


if __name__=='__main__':
    unittest.main()
