"""Resolve candidate references through Crossref; keep uncertain matches out of verified CSV."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from difflib import SequenceMatcher
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import time
import unicodedata
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'results/ref_metadata'
CACHE.mkdir(parents=True, exist_ok=True)


def norm(text):
    text = re.sub('<[^>]+>', '', html.unescape(text))
    return ''.join(c for c in unicodedata.normalize('NFKD', text.lower()) if c.isalnum())


def get_json(url):
    path = CACHE / (hashlib.sha256(url.encode()).hexdigest() + '.json')
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={'User-Agent': 'ConcreteCP-Research/0.1 (bibliographic verification)'}), timeout=40) as r:
                d = json.load(r)
            path.write_text(json.dumps(d, ensure_ascii=False, indent=2))
            return d
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def resolve(item):
    out = dict(item)
    out['requested_title'] = item['title']
    out['checked_at_utc'] = datetime.now(timezone.utc).isoformat()
    try:
        if item.get('registry') == 'datacite':
            source = 'https://api.datacite.org/dois/' + item['doi']
            a = get_json(source)['data']['attributes']
            title = a['titles'][0]['title']
            similarity = SequenceMatcher(None, norm(item['title']), norm(title)).ratio()
            out.update(title=title, doi=a['doi'], authors='; '.join(x['name'] for x in a['creators']),
                       year=a['publicationYear'], journal=a['publisher'], publisher=a['publisher'],
                       type=a['types']['resourceTypeGeneral'], url=a['url'],
                       title_similarity=similarity, dates={'publicationYear': a['publicationYear']},
                       metadata_source=source, content_review_status='metadata_only',
                       verification_status='datacite_verified' if similarity >= 0.94 else 'manual_review_required')
            return out
        if item.get('doi'):
            d = get_json('https://api.crossref.org/works/' + quote(item['doi'], safe='/'))['message']
        else:
            q = urlencode({'query.title': item['title'], 'rows': 4})
            choices = get_json('https://api.crossref.org/works?' + q)['message']['items']
            d = max(choices, key=lambda x: SequenceMatcher(None, norm(item['title']), norm(' '.join(x.get('title', [])))).ratio())
        title = re.sub(r'\s+', ' ', re.sub('<[^>]+>', '', html.unescape(' '.join(d.get('title', []))))).strip()
        similarity = SequenceMatcher(None, norm(item['title']), norm(title)).ratio()
        years = {k: d[k]['date-parts'][0] for k in ('published', 'published-online', 'published-print', 'issued') if k in d}
        dates = [v for v in years.values() if v]
        year = d.get('published', d.get('issued', {'date-parts': [[0]]}))['date-parts'][0][0]
        authors = '; '.join(' '.join(filter(None, [a.get('given'), a.get('family')])) for a in d.get('author', []))
        out.update(title=title, doi=d.get('DOI', ''), authors=authors, year=year,
                   journal=html.unescape('; '.join(d.get('container-title', []))),
                   publisher=d.get('publisher', ''), type=d.get('type', ''),
                   url=d.get('URL', ''), title_similarity=similarity, dates=years,
                   abstract=d.get('abstract', ''), content_review_status='metadata_only')
        complete = bool(out['doi'] and title and authors and dates)
        out['verification_status'] = 'crossref_verified' if similarity >= 0.94 and complete else 'manual_review_required'
        out['metadata_source'] = 'https://api.crossref.org/works/' + out['doi']
    except Exception as exc:
        out['verification_status'] = 'unresolved'
        out['error'] = f'{type(exc).__name__}: {exc}'
    return out


def main():
    requests = json.loads((ROOT / 'configs/reference_requests.json').read_text())
    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(resolve, x) for x in requests]):
            r = future.result()
            records.append(r)
            print(r['verification_status'], r.get('doi', ''), r.get('year', ''), r['title'], flush=True)
            (ROOT / 'results/reference_verification.json').write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
    fields = ['topic', 'title', 'authors', 'year', 'journal', 'doi', 'url',
              'verification_status', 'title_similarity', 'content_review_status', 'metadata_source']
    verified = sorted((x for x in records if x['verification_status'] in ('crossref_verified','datacite_verified')), key=lambda x: (x['topic'], x['doi']))
    with (ROOT / 'paper/refs_candidates.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(verified)
    summary = {'checked_requests': len(records),
               'crossref_verified': sum(x['verification_status']=='crossref_verified' for x in verified),
               'datacite_verified': sum(x['verification_status']=='datacite_verified' for x in verified),
               'total_verified': len(verified),
               'unresolved_or_manual': len(records)-len(verified),
               'recent_definition': 'Crossref published year in 2024, 2025, or 2026',
               'recent_count': sum(x['year'] in (2024, 2025, 2026) for x in verified)}
    summary['recent_fraction'] = summary['recent_count'] / len(verified) if verified else None
    (ROOT / 'results/reference_summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
