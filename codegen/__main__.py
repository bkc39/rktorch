import sys

from . import census, generate

match sys.argv[1:]:
    case []:
        generate.main()
    case ["census", *options]:
        census.main(options)
    case _:
        sys.exit("usage: codegen [census [--manifest PATH]]")
