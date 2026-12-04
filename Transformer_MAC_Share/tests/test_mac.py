import unittest
from transformer_mac_share import ModelSpec, standard_spec, macs_for_length, aggregate_macs, picture_sequence_length

class TestMACCount(unittest.TestCase):
    def test_single_layer_example(self):
        spec = ModelSpec(hidden=4, intermediate=8, layers=1, heads=2)
        ans = macs_for_length(spec, 3)
        self.assertEqual(ans['Q_proj'], 48)
        self.assertEqual(ans['QK_matmul'], 36)  # 2 heads * 3*3*2
        self.assertEqual(ans['PV_matmul'], 36)
        self.assertEqual(ans['FFN_linear2'], 96)
        self.assertEqual(sum(ans.values()), 4*48 + 2*36 + 2*96)

    def test_vit_deit_tokens(self):
        self.assertEqual(picture_sequence_length(standard_spec('vit')), 197)
        self.assertEqual(picture_sequence_length(standard_spec('deit')), 198)

    def test_padding_and_shares(self):
        spec = standard_spec('bert-sst2')
        data = aggregate_macs([8, 16, 6], spec, 2)
        unpadded = data['unpadded'][0]
        padded, lengths = data['batch_padded']
        self.assertEqual(lengths, [16, 16, 6])
        self.assertEqual(unpadded['PV_matmul'], 12*768*(8*8+16*16+6*6))
        self.assertEqual(padded['PV_matmul'], 12*768*(16*16*2+6*6))
        self.assertEqual(unpadded['FFN_linear2'], 12*768*3072*(8+16+6))
        self.assertGreater(sum(padded.values()), sum(unpadded.values()))

    def test_ffn2_fraction_less_than_half(self):
        for name, n in [('bert-qnli', 128), ('vit', 197), ('deit', 198)]:
            ans = macs_for_length(standard_spec(name), n)
            total = sum(ans.values())
            self.assertTrue(.30 < ans['FFN_linear2']/total < .34)
            self.assertAlmostEqual(ans['QK_matmul'], ans['PV_matmul'])

if __name__ == '__main__':
    unittest.main()
