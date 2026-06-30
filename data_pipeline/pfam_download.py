# pfam_parser.py — Download and parse Pfam-A seed alignments
import os, requests
from tqdm import tqdm

PFAM_URL = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.fasta.gz"
CLANS_URL = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.clans.tsv.gz"

def download_pfam(out_dir: str = "data/raw") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for name, url in [("fasta", PFAM_URL), ("clans", CLANS_URL)]:
        dst = os.path.join(out_dir, os.path.basename(url))
        if not os.path.exists(dst):
            print(f"Downloading {name}...")
            r = requests.get(url, stream=True)
            with open(dst, "wb") as f:
                for chunk in tqdm(r.iter_content(1 << 20)):
                    f.write(chunk)
        paths[name] = dst
    return paths

if __name__ == "__main__":
    paths = download_pfam()
    print("Downloaded files:")
    for name, path in paths.items():
        print(f"  {name}: {path}")