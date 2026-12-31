import ctypes
import struct
import unittest
from array import array

import trit

# A round trip through Python floats changes the bits of a signaling NaN.
RAW = struct.pack("=ffI", -0.0, 0.25, 0x7F800001)


class FloatViews(unittest.TestCase):
    """`_samples` copies the bytes of a contiguous float32 view."""

    def test_writable_view(self):
        _, count, owner = trit._samples(memoryview(bytearray(RAW)).cast("f"))
        self.assertEqual((count, owner.tobytes()), (3, RAW))

    def test_read_only_view(self):
        _, count, owner = trit._samples(memoryview(RAW).cast("f"))
        self.assertEqual((count, owner.tobytes()), (3, RAW))

    def test_view_at_an_odd_address(self):
        view = memoryview(b"_" + RAW)[1:].cast("f")
        pointer, count, owner = trit._samples(view)
        address = ctypes.addressof(pointer.contents)
        self.assertEqual(address % ctypes.alignment(ctypes.c_float), 0)
        self.assertEqual((address, count), owner.buffer_info())

    def test_view_that_changes_afterwards(self):
        source = bytearray(RAW)
        with memoryview(source).cast("f") as view:
            _, _, owner = trit._samples(view)
        source[:] = bytes(len(RAW))
        self.assertEqual(owner.tobytes(), RAW)


class NoViews(unittest.TestCase):
    """`_samples` lends a float32 array, and converts any other sequence."""

    def test_float_array(self):
        samples = array("f", [0.5, -1])
        _, count, owner = trit._samples(samples)
        self.assertEqual(count, 2)
        self.assertIs(owner, samples)

    def test_list(self):
        _, count, owner = trit._samples([0.5, -1])
        self.assertEqual((count, owner), (2, array("f", [0.5, -1])))


class OtherViews(unittest.TestCase):
    """`_samples` converts every other view value by value, or refuses it."""

    FLOATS = memoryview(array("f", [0.5, -1, 0.25, 0]))

    def assert_samples(self, view, expected):
        _, count, owner = trit._samples(view)
        self.assertEqual((count, owner), (len(expected), array("f", expected)))

    def test_every_second_float(self):
        self.assert_samples(self.FLOATS[::2], [0.5, 0.25])

    def test_floats_in_reverse(self):
        self.assert_samples(self.FLOATS[::-1], [0, 0.25, -1, 0.5])

    def test_no_floats(self):
        self.assert_samples(self.FLOATS[:0], [])

    def test_doubles(self):
        self.assert_samples(memoryview(array("d", [0.1, -0.5])), [0.1, -0.5])

    def test_integers(self):
        self.assert_samples(memoryview(array("i", [1, -1])), [1, -1])

    def test_bytes(self):
        self.assert_samples(memoryview(b"\x00\x01"), [0, 1])

    def test_two_dimensions(self):
        with self.assertRaises(NotImplementedError):
            trit._samples(memoryview(bytes(16)).cast("f", (2, 2)))

    def test_big_endian_floats(self):
        with self.assertRaises(NotImplementedError):
            trit._samples(memoryview((ctypes.c_float.__ctype_be__ * 2)()))
