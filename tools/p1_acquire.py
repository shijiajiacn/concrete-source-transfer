"""Acquire licensed public datasets and preserve provenance. Never execute remote code."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'results/p1_sources'
CACHE.mkdir(parents=True, exist_ok=True)
RAW = ROOT / 'data/raw'
HEADERS = {'User-Agent': 'ConcreteCP-Research/0.1',
           'Accept': 'application/vnd.mendeley-public-dataset.1+json, application/json, */*'}
ALLOWED = {'CC BY 4.0', 'CC0 1.0', 'MIT'}


def fetch(url, dest):
    dest = Path(dest)
    if dest.exists():
        return dest.read_bytes()
    last = None
    for attempt in range(2):
        try:
            with urlopen(Request(url, headers=HEADERS), timeout=50) as r:
                b = r.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b)
            return b
        except Exception as exc:
            last = exc
            if attempt == 0:
                time.sleep(1)
    raise last


def record_file(url, dest, expected=None):
    b = fetch(url, dest)
    digest = hashlib.sha256(b).hexdigest()
    fetched_url = url
    # Some official endpoints return a JSON download redirect instead of HTTP 302.
    # Follow only the HTTPS URL the public endpoint explicitly supplies.
    if expected and digest.lower() != expected.lower() and b.lstrip().startswith(b'{'):
        wrapper = json.loads(b)
        redirect = wrapper.get('url')
        if redirect and not wrapper.get('error') and urlparse(redirect).scheme == 'https':
            wrapper_path = CACHE / (Path(dest).name + '.download-response.json')
            wrapper_path.write_bytes(b)
            with urlopen(Request(redirect, headers=HEADERS), timeout=50) as response:
                b = response.read()
            Path(dest).write_bytes(b)
            digest = hashlib.sha256(b).hexdigest()
            fetched_url = redirect
    # The repository also publishes a file_viewed endpoint with identical file bytes.
    # A transient application error at file_downloaded must never bypass the checksum.
    if expected and digest.lower() != expected.lower() and url.endswith('/file_downloaded'):
        (CACHE / (Path(dest).name + '.failed-download.bin')).write_bytes(b)
        alternate = url.removesuffix('/file_downloaded') + '/file_viewed'
        with urlopen(Request(alternate, headers=HEADERS), timeout=50) as response:
            candidate = response.read()
        if hashlib.sha256(candidate).hexdigest().lower() == expected.lower():
            b = candidate
            digest = hashlib.sha256(b).hexdigest()
            Path(dest).write_bytes(b)
            fetched_url = alternate
    if expected and digest.lower() != expected.lower():
        (CACHE / (Path(dest).name + '.failed-download.bin')).write_bytes(b)
        Path(dest).unlink(missing_ok=True)
        raise ValueError('SHA-256 mismatch: ' + str(dest))
    Path(dest).chmod(0o444)
    return {'path': str(Path(dest).relative_to(ROOT)), 'url': url, 'fetched_url': fetched_url,
            'downloaded_at_utc': datetime.now(timezone.utc).isoformat(),
            'sha256': digest, 'bytes': len(b), 'provider_sha256_verified': bool(expected)}


def mendeley(label, did, version):
    url = f'https://data.mendeley.com/datasets/{did}/{version}'
    d = {'dataset_id': label, 'repository_id': did, 'version': version,
         'landing_url': url, 'files': [], 'status': 'failed'}
    try:
        html = fetch(url, CACHE / f'{label}_page.html').decode()
        marker = 'window.INITIAL_STATE = '
        state, _ = json.JSONDecoder().raw_decode(html.split(marker, 1)[1])
        snapshot = state['dataset']['snapshot']
        (CACHE / f'{label}_metadata.json').write_text(json.dumps(snapshot, ensure_ascii=False, indent=2))
        licence = snapshot['licence']
        d.update(title=snapshot['name'], doi=snapshot['doi'], license=licence['short_name'],
                 license_url=licence['url'], metadata_path=f'results/p1_sources/{label}_metadata.json')
        if d['license'] not in ALLOWED:
            d['status'] = 'license_requires_author_review'
            return d
        base = f'https://data.mendeley.com/public-api/datasets/{did}'
        folder_list = json.loads(fetch(base + f'/folders/{version}', CACHE / f'{label}_folders.json'))
        folders = ['root'] + [x['id'] for x in folder_list]
        seen = set()
        for folder in folders:
            start = 0
            while True:
                query = urlencode({'folder_id': folder, 'version': version, '$start': start, '$limit': 1000})
                listing = json.loads(fetch(base + '/files?' + query,
                                          CACHE / f'{label}_listing_{folder}_{start}.json'))
                for f in listing:
                    if f['id'] in seen:
                        continue
                    seen.add(f['id'])
                    name = Path(f['filename']).name
                    if not name or name in {'.', '..'}:
                        raise ValueError('Invalid data file name')
                    details = f['content_details']
                    item = record_file(details['download_url'], RAW / label / name,
                                       details.get('sha256_hash'))
                    item['provider_file_id'] = f['id']
                    d['files'].append(item)
                if len(listing) < 1000:
                    break
                start += 1000
        d['status'] = 'downloaded' if d['files'] else 'no_files_found'
    except Exception as exc:
        d['error'] = f'{type(exc).__name__}: {exc}'
    return d


def uci():
    d = {'dataset_id': 'D1', 'title': 'Concrete Compressive Strength',
         'landing_url': 'https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength',
         'doi': '10.24432/C5PK67', 'files': [], 'status': 'failed'}
    try:
        html = fetch(d['landing_url'], CACHE / 'D1_page.html').decode()
        if 'creativecommons.org/licenses/by/4.0' not in html:
            d['status'] = 'license_requires_author_review'
            return d
        d.update(license='CC BY 4.0', license_url='https://creativecommons.org/licenses/by/4.0/')
        d['files'].append(record_file(
            'https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip',
            RAW / 'D1/uci_concrete.zip'))
        d['status'] = 'downloaded'
    except Exception as exc:
        d['error'] = f'{type(exc).__name__}: {exc}'
    return d


def boxcrete():
    d = {'dataset_id': 'D3', 'landing_url': 'https://github.com/facebookresearch/SustainableConcrete',
         'files': [], 'status': 'failed'}
    try:
        head = json.loads(fetch('https://api.github.com/repos/facebookresearch/SustainableConcrete/commits/main',
                                CACHE / 'D3_github_head.json'))
        rev = head['sha']
        d['git_revision'] = rev
        base = f'https://raw.githubusercontent.com/facebookresearch/SustainableConcrete/{rev}/'
        text = fetch(base + 'LICENSE', CACHE / 'D3_LICENSE.txt').decode()
        if 'MIT License' not in text or 'Permission is hereby granted' not in text:
            d['status'] = 'license_requires_author_review'
            return d
        d.update(license='MIT', license_url=base + 'LICENSE')
        for name in ['LICENSE', 'README.md', 'data/boxcrete_data.csv']:
            d['files'].append(record_file(base + name, RAW / 'D3' / Path(name).name))
        d['status'] = 'downloaded'
    except Exception as exc:
        d['error'] = f'{type(exc).__name__}: {exc}'
    return d


def main():
    jobs = [uci, boxcrete,
            lambda: mendeley('D2', 'npwgdyy4np', 2),
            lambda: mendeley('D4', 'pz38ys9pdx', 1),
            lambda: mendeley('D5', 'zrsbhndz9f', 1),
            lambda: mendeley('D6', 'n7fmt6kz2v', 1)]
    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(fn) for fn in jobs]):
            d = future.result()
            records.append(d)
            print(d['dataset_id'], d['status'], d.get('error', ''), flush=True)
            (ROOT / 'results/data_acquisition.json').write_text(json.dumps(
                sorted(records, key=lambda x: x['dataset_id']), ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
