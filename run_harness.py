#!/usr/bin/env python3
"""Run this isolated source tree without changing the installed DuetCrafter command."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from duetcrafter.interfaces.cli import main
if __name__=='__main__':
    main()
