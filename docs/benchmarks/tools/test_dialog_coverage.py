import unittest

import dialog_coverage as c


class Coverage(unittest.TestCase):
    def test_dynamic_program_allows_alternate_decompositions(self):
        self.assertEqual(c.shortest(b"geld",[b"ge",b"l",b"d",b"g",b"eld"]),2)
        self.assertEqual(c.shortest(b"abcd",[b"abc",b"ab",b"cd"]),2)
        self.assertIsNone(c.shortest(b"abcd",[b"abc",b"ab",b"c"]))
        self.assertIsNone(c.shortest(b"x",[]))
        self.assertEqual(c.shortest(b"\xc3\xa4",[b"\xc3",b"\xa4"]),2)
        with self.assertRaises(ValueError):
            c.shortest(b"m",[b""])

    def test_byte_fallback_and_invalid_inventory(self):
        lines=["0\t4\t0\t","1\t0\t4\t"]+[f"{2+i}\t1\t1\t{i:02x}" for i in range(256)]
        lines.extend(["258\t1\t0\t6162","--","258","197,166"])
        ports,words=c.parse(iter(lines),["ab","ä"])
        self.assertEqual(words,{"ab":[258],"ä":[197,166]})
        self.assertEqual(c.shortest(b"ab",[p.text for p in ports if p.text and p.answer]),2)
        for i,v in [(2,"2\t0\t1\t01"),(0,"0\t3\t0\t"),(3,"4\t0\t1\t01"),
                    (-2,"2,3"),(-1,"1,197,166"),(-1,"299")]:
            altered=lines.copy()
            altered[i]=v
            with self.assertRaises(ValueError):
                c.parse(iter(altered),["ab","ä"])
