"""Start the non-agent lab on loopback only."""
import argparse
from pathlib import Path

from streamlit.web import cli


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8501)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('Port must be in 1..65535')
    cli.main(args=['run', str(Path(__file__).with_name('local_lab.py')),
                   '--server.address=127.0.0.1', f'--server.port={args.port}',
                   '--server.headless=true', '--browser.gatherUsageStats=false'],
             standalone_mode=False)


if __name__ == '__main__':
    main()
