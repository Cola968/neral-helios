import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import relay

class RelayTests(unittest.TestCase):
    def test_public_refused(self):
        with patch.object(relay,'gh',return_value={'visibility':'public','private':False}) as gh:
            with self.assertRaises(PermissionError): relay.publish('owner/repo',1,{'schema':1})
            self.assertEqual(gh.call_count,1)
    def test_private_update(self):
        with patch.object(relay,'gh',side_effect=[{'visibility':'private','private':True},{'title':relay.TITLE,'state':'open'},{'number':1}]) as gh:
            relay.publish('owner/repo',1,{'schema':1,'step':20})
            args=gh.call_args.args
            self.assertIn('PATCH',args[0])
            self.assertIn('"step": 20',args[1]['body'])
    def test_wrong_issue_refused(self):
        with patch.object(relay,'gh',side_effect=[{'visibility':'private','private':True},{'title':'other','state':'open'}]):
            with self.assertRaises(PermissionError): relay.publish('owner/repo',1,{})
    def test_invalid_repo(self):
        with self.assertRaises(ValueError): relay.publish('https://host/path',1,{})
