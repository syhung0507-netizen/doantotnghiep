import unittest

from prepare_mobilenet_round2 import split_preserving_holdouts


class Round2SplitChecks(unittest.TestCase):
    def test_existing_holdouts_remain_isolated_and_new_sources_are_train_only(self):
        old=[dict(source_group=split,label=label,split=split)
             for split in ('train','validation','test') for label in ('OK','BRIDGE')]
        current=[dict(row) for row in old]+[dict(source_group='new_pcb',label='BRIDGE')]
        assignment=split_preserving_holdouts(current,old)
        self.assertEqual(assignment,dict(train='train',validation='validation',test='test',new_pcb='train'))
        self.assertEqual(old[0]['split'],'train')

    def test_leaky_round1_assignment_is_rejected(self):
        old=[dict(source_group='same_pcb',label='OK',split='train'),
             dict(source_group='same_pcb',label='BRIDGE',split='test')]
        with self.assertRaisesRegex(ValueError,'crosses splits'):
            split_preserving_holdouts(old,old)


if __name__=='__main__':
    unittest.main()
