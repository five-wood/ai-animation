"""Regression for opening a real v1 SQL schema with a frozen historical report.
No historical code, resampling, original DCC files or live database are required.
"""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json, os, sqlite3, unittest
from motionbench import demo
from motionbench.server import initdb, get_report, list_reports, rescore, pack, compact


class PreserveV1Store(unittest.TestCase):
    def test_additive_metadata_not_a_silent_regrade(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ,{'MOTIONBENCH_DB':str(Path(folder)/'legacy.sqlite3')}):
            name='abcd'*8; review={'decision':'repair','minutes':9,'note':'曾人工评判'}
            raw={'sample':demo.example(),'reference':None,'settings':demo.SETTINGS.copy(),
                 'report':{'version':'motionbench-1.0.0-provisional','overall':17.5,'verdict':'历史结论'}}
            b=pack(raw)
            with closing(sqlite3.connect(os.environ['MOTIONBENCH_DB'])) as conn, conn:
                conn.execute('create table runs (id text primary key,created text not null,name text,clip text,category text,overall real,verdict text,payload blob not null,review text)')
                conn.execute('insert into runs values (?,?,?,?,?,?,?,?,?)',(name,'2020-01-01','old','old','general',17.5,'历史结论',b,json.dumps(review)))
            initdb();initdb()
            row=get_report(name); self.assertEqual(row['report'],raw['report']); self.assertEqual(row['review'],review)
            listing=list_reports()['items'][0]; self.assertEqual(listing['version'],'motionbench-1.0.0-provisional');self.assertEqual(listing['contactMode'],'auto');self.assertIsNone(listing['parentId'])
            child=rescore(name,compact({'settings':demo.SETTINGS})); self.assertEqual(child['parentId'],name)
            self.assertEqual(child['report']['lineage']['parentVersion'],raw['report']['version']);self.assertEqual(get_report(child['id'])['sample'],raw['sample'])
            with closing(sqlite3.connect(os.environ['MOTIONBENCH_DB'])) as conn:
                self.assertEqual(conn.execute('select payload from runs where id=?',(name,)).fetchone()[0],b)
                self.assertEqual(len(conn.execute('pragma table_info(runs)').fetchall()),9)
                # Verify rolling back the executable alone would not break the old nine-value INSERT.
                conn.execute('insert into runs values (?,?,?,?,?,?,?,?,?)',('efef'*8,'2020','old-2','old','general',17.5,'历史结论',b,None));conn.commit()
            self.assertEqual(get_report(name)['review'],review)
