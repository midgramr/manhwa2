import sys

from manhwa2.helpers import patch_panel


def main() -> None:
    """Patch the panel path read from stdin."""
    path = sys.stdin.readline().strip()
    patch_panel(path)


if __name__ == "__main__":
    main()
