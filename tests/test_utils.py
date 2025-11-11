import unittest
from ECPer import normalize_text, merge_rects

class TestUtils(unittest.TestCase):
    def test_normalize(self):
        s = 'This -\nIs, a Test!'
        self.assertEqual(normalize_text(s), 'this is a test')

    def test_merge_rects(self):
        rects = [(10,10,20,20),(19,12,30,22),(100,100,110,110)]
        merged = merge_rects(rects, gap=3)
        # expect two rect groups
        self.assertEqual(len(merged), 2)

if __name__ == '__main__':
    unittest.main()
