"""The first Python code of Elmer Studio.app: launcher.c runs this file from Contents/Resources."""
import os
import sys


def prepare(resources):
    sys.frozen = True                    # a packaged build: no git, no Python of its own to offer to other programs
    os.environ.setdefault("ELMERSTUDIO_BUNDLE", os.path.join(resources, "solvers"))      # core/solvers.py: its Elmer
    if os.getcwd() == "/":               # started from the Finder: open and save dialogs begin in the home folder
        os.chdir(os.path.expanduser("~"))


if __name__ == "__main__":
    prepare(os.path.dirname(os.path.abspath(__file__)))
    from elmerstudio.app import main
    sys.exit(main())
