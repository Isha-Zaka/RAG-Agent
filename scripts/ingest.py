"""Compatibility entry point. V6 uses incremental synchronization, not --replace."""
from scripts.sync import main

if __name__ == "__main__":
    main()
