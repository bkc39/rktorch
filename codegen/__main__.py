import sys

from . import census, generate

match sys.argv[1:]:
    case []:
        generate.main()
    case ["census", *options]:
        census.main(options)
    case ["test", *options]:
        import unittest
        unittest.main("codegen.test_generate", argv=["codegen test", *options])
    case _:
        sys.exit("usage: codegen [census [--manifest PATH] | test [NAME ...]]")
