import ctypes
import struct
import unittest
from array import array

import trit


class SamplesTest(unittest.TestCase):
    def test_float_view_is_an_aligned_snapshot(self):
        # A round trip through Python floats changes the bits of a signaling NaN.
        raw = struct.pack("=ffI", -0.0, 0.25, 0x7F800001)
        for readonly in (False, True):
            with self.subTest(readonly=readonly):
                source = bytearray(b"_" + raw + b"_")
                view = memoryview(source)[1:-1].cast("f")
                if readonly:
                    view = view.toreadonly()
                pointer, count, owner = trit._samples(view)
                view.release()
                source[1:-1] = bytes(len(raw))
                address = ctypes.addressof(pointer.contents)
                self.assertEqual(address % ctypes.alignment(ctypes.c_float), 0)
                self.assertEqual((address, count), owner.buffer_info())
                self.assertEqual(count, 3)
                self.assertEqual(owner.tobytes(), raw)

    def test_other_views_convert_by_value(self):
        floats = memoryview(array("f", [0.5, -1, 0.25, 0]))
        for view in (floats[::2], floats[::-1], floats[:0], memoryview(array("d", [0.1, -0.5])),
                     memoryview(array("i", [1, -1])), memoryview(b"\x00\x01")):
            with self.subTest(view=view):
                _, count, owner = trit._samples(view)
                self.assertEqual(count, len(view))
                self.assertEqual(owner, array("f", view))

    def test_unsupported_views_still_raise(self):
        matrix = memoryview(bytes(16)).cast("f", (2, 2))
        big_endian = memoryview((ctypes.c_float.__ctype_be__ * 2)())
        for view in (matrix, big_endian):
            with self.subTest(view=view), self.assertRaises(NotImplementedError):
                trit._samples(view)
