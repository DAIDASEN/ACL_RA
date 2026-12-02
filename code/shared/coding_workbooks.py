"""Read the supplied XLSX files and fill only D2:D673 without openpyxl.

Other ZIP members, worksheet values, styles and formulas remain untouched.
The PI sampling key must never be included in a coder delivery archive.
"""
from copy import deepcopy
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree as E
import posixpath

M='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
NS={'m':M,'r':R}
E.register_namespace('',M)


def worksheet(blob, name):
    with ZipFile(BytesIO(blob)) as z:
        wb=E.fromstring(z.read('xl/workbook.xml'))
        rel={e.get('Id'):e.get('Target') for e in E.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        sh=next(e for e in wb.find('m:sheets',NS) if e.get('name')==name)
        target=rel[sh.get('{'+R+'}id')]
        part=target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/'+target)
        strings=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            strings=[''.join(x.text or '' for x in si.findall('.//m:t',NS)) for si in E.fromstring(z.read('xl/sharedStrings.xml'))]
        root=E.fromstring(z.read(part))
        rows=[]
        for row in root.findall('m:sheetData/m:row',NS):
            values={}
            for cell in row:
                col=''.join(c for c in cell.get('r') if c.isalpha())
                v=cell.find('m:v',NS)
                value=v.text if v is not None else ''.join(e.text or '' for e in cell.findall('.//m:t',NS))
                if cell.get('t')=='s' and value:value=strings[int(value)]
                values[col]=value or ''
            rows.append((int(row.get('r')),values))
        return part,root,rows


def rows(blob,name):
    return [values for _,values in worksheet(blob,name)[2]]


def fill_d_column(blob,records):
    part,root,parsed=worksheet(blob,'提取核对')
    original=deepcopy(root)
    assert parsed[0][1].get('D')=='AI 提取内容（由 RA 填写）'
    count=0
    for row in root.findall('m:sheetData/m:row',NS):
        number=int(row.get('r'))
        if number==1:continue
        values=dict(parsed)[number]
        code,field=values['A'],values['B']
        value=records[code][field]
        if values.get('D') and values['D']!=value:
            raise ValueError(f'Refusing to replace an existing D value: {code}/{field}')
        cell=next((c for c in row if c.get('r')=='D'+str(number)),None)
        if cell is None:raise ValueError('Template D cell missing')
        cell.set('t','inlineStr')
        for child in list(cell):cell.remove(child)
        text=E.SubElement(E.SubElement(cell,'{'+M+'}is'),'{'+M+'}t')
        text.text=value
        text.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
        count+=1
    assert count==672
    # Compare the worksheet after removing only the authorized D data cells.
    for tree in [root,original]:
        for row in tree.findall('m:sheetData/m:row',NS):
            if row.get('r')=='1':continue
            for cell in list(row):
                if cell.get('r')=='D'+row.get('r'):row.remove(cell)
    assert E.tostring(root)==E.tostring(original),'Changed a non-D cell'
    # Restore filled root from the validated construction, retaining cell formatting.
    part,root,_=worksheet(blob,'提取核对')
    for row in root.findall('m:sheetData/m:row',NS):
        number=int(row.get('r'))
        if number==1:continue
        values=dict(parsed)[number]
        cell=next(c for c in row if c.get('r')=='D'+str(number))
        cell.set('t','inlineStr')
        for child in list(cell):cell.remove(child)
        t=E.SubElement(E.SubElement(cell,'{'+M+'}is'),'{'+M+'}t')
        t.text=records[values['A']][values['B']]
    output=BytesIO()
    with ZipFile(BytesIO(blob)) as source,ZipFile(output,'w',ZIP_DEFLATED) as target:
        for info in source.infolist():
            target.writestr(info,E.tostring(root,encoding='utf-8',xml_declaration=True) if info.filename==part else source.read(info.filename))
    return output.getvalue()
