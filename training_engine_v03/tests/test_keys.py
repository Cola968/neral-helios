import unittest
from engine import artifact_inputs, classify_integer

class KeyTests(unittest.TestCase):
    def test_requires_context(self):
        with self.assertRaises(ValueError): artifact_inputs('answer',task='a',checkpoint='b')
    def test_checkpoint_invalidates(self):
        k=dict(task='a',checkpoint='b',tokenizer='c',prompt_template='d',generation={'seed':42,'max_new_tokens':512},sample=0,runtime='e')
        self.assertNotEqual(artifact_inputs('answer',**k),artifact_inputs('answer',**{**k,'checkpoint':'new'}))
    def test_contamination_index_invalidates(self):
        k=dict(task='a',encoder='b',index='c',threshold=.88,policy='d')
        self.assertNotEqual(artifact_inputs('contamination',**k),artifact_inputs('contamination',**{**k,'index':'changed'}))
    def test_wrong_namespace(self):
        with self.assertRaises(ValueError): artifact_inputs('bad',a=1)
    def test_contradictory_box_and_final(self):
        self.assertEqual(classify_integer('\\boxed{13}\nFINAL: 12','stop',12),'unparseable')
