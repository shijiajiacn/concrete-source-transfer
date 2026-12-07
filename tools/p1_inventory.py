"""Inventory workbook structure and source IDs without examining strength-label values."""
from collections import Counter
import csv
import io
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile, is_zipfile

ROOT = Path(__file__).resolve().parents[1]
NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def xlsx_sheets(path):
    with ZipFile(path) as z:
        strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            strings = [''.join(n.itertext()) for n in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si', NS)]
        book = ET.fromstring(z.read('xl/workbook.xml'))
        rels = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        mapping = {r.get('Id'): r.get('Target') for r in rels}
        for sheet in book.findall('m:sheets/m:sheet', NS):
            rid = sheet.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
            target = mapping[rid].lstrip('/')
            member = target if target.startswith('xl/') else 'xl/' + target
            root = ET.fromstring(z.read(member))
            rows = root.findall('m:sheetData/m:row', NS)
            def value(c):
                v = c.find('m:v', NS)
                if c.get('t') == 's' and v is not None:
                    return strings[int(v.text)]
                if c.get('t') == 'inlineStr':
                    return ''.join(c.find('m:is', NS).itertext())
                return v.text if v is not None else None
            # Keep first input-cell occupancy and source tags; never parse target columns.
            header_rows = 2 if path.parent.name == 'D6' else 1
            header_cells = {}
            for row in rows[:header_rows]:
                for c in row.findall('m:c', NS):
                    col = re.sub(r'\d', '', c.get('r'))
                    if c.get('t') in ('s', 'inlineStr'):
                        text = value(c)
                        if text:
                            header_cells[col] = text.strip()
            # First input feature: B for D6 Literature (A contains merged references).
            first = 'B' if path.parent.name == 'D6' and sheet.get('name').strip() == 'Literature' else 'A'
            source_counts = Counter()
            reference_strings = set()
            data_rows = 0
            for row in rows[header_rows:]:
                cells = {re.sub(r'\d', '', c.get('r')): c for c in row.findall('m:c', NS)}
                if first in cells and value(cells[first]) not in (None, ''):
                    data_rows += 1
                    if path.name == 'SCM-based concrete.xlsx':
                        mix = value(cells['A'])
                        match = re.match(r'^(R\d+)', mix or '')
                        if match:
                            source_counts[match.group(1)] += 1
                        else:
                            source_counts['unparsed'] += 1
                if path.parent.name == 'D6' and sheet.get('name').strip() == 'Literature':
                    if 'A' in cells:
                        text = value(cells['A'])
                        if text:
                            reference_strings.add(text)
            d = {'sheet': sheet.get('name'), 'headers': header_cells,
                 'header_rows': header_rows, 'row_count_by_nonempty_first_input': data_rows,
                 'xml_row_count_including_headers_and_formatting': len(rows),
                 'strength_label_values_examined': False}
            if source_counts:
                d['source_counts_from_mix_id'] = dict(source_counts)
                d['source_count'] = len([s for s in source_counts if s != 'unparsed'])
                d['unparsed_mix_id_count'] = source_counts.get('unparsed', 0)
                d['sources_with_at_least_8_raw_rows'] = sum(n >= 8 for s, n in source_counts.items() if s != 'unparsed')
            if reference_strings:
                d['reference_cell_distinct_count'] = len(reference_strings)
            yield d


def main():
    acquisition = json.loads((ROOT / 'results/data_acquisition.json').read_text())
    records = []
    for dataset in acquisition:
        d = {k: v for k, v in dataset.items() if k != 'files'}
        d['file_inventories'] = []
        if dataset['status'] != 'downloaded':
            records.append(d)
            continue
        for item in dataset['files']:
            path = ROOT / item['path']
            if path.suffix.lower() == '.xlsx':
                d['file_inventories'].append({'path': item['path'], 'sheets': list(xlsx_sheets(path))})
        if dataset['dataset_id'] == 'D1':
            import xlrd
            with ZipFile(ROOT / dataset['files'][0]['path']) as z:
                members = z.namelist()
                name = next(x for x in members if x.lower().endswith('.xls'))
                book = xlrd.open_workbook(file_contents=z.read(name), on_demand=True)
                s = book.sheet_by_index(0)
                d['file_inventories'].append({'zip_member': name, 'data_rows': s.nrows-1,
                    'headers': s.row_values(0), 'strength_label_values_examined': False})
        if dataset['dataset_id'] == 'D3':
            with (ROOT / 'data/raw/D3/boxcrete_data.csv').open() as f:
                reader = csv.DictReader(f)
                header = reader.fieldnames
                rows = [{k: r[k] for k in ['Mix Name','Material Source','Coarse Aggregates (kg/m3)','Time']}
                        for r in reader]
            d['file_inventories'].append(dict(path='data/raw/D3/boxcrete_data.csv', headers=header,
                data_rows=len(rows), source_counts=dict(Counter(r['Material Source'] for r in rows)),
                unique_mix_name_source_pairs=len({(r['Material Source'],r['Mix Name']) for r in rows}),
                ages=dict(Counter(r['Time'] for r in rows)),
                zero_coarse_aggregate_rows=sum(float(r['Coarse Aggregates (kg/m3)'] or 0)==0 for r in rows),
                strength_label_values_examined=False))
        records.append(d)
    out = ROOT / 'results/data_inventory.json'
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
    print(out)


if __name__ == '__main__':
    main()
