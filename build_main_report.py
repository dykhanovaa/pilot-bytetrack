"""Build Word copy of the main statistical report (bundled document runtime)."""
from pathlib import Path
from lxml import html
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
ROOT=Path(__file__).resolve().parent
folder=ROOT/'main_batch_runs/2026-12-03_01-55-22/analysis'
doc=Document();section=doc.sections[0]
section.page_width=Inches(8.5);section.page_height=Inches(11)
section.top_margin=section.bottom_margin=section.left_margin=section.right_margin=Inches(1)
for name in ['Normal','Title','Heading 1','Heading 2','Caption','Footer']:
    style=doc.styles[name];style.font.name='Times New Roman';style.font.color.rgb=RGBColor(0,0,0)
    style.font.size=Pt(12 if name in ['Normal','Footer'] else 18 if name=='Title' else 15 if name.startswith('Heading') else 10)
    style.paragraph_format.line_spacing=1.1;style.paragraph_format.space_after=Pt(6)
    for rfonts in style.element.xpath('./w:rPr/w:rFonts'):
        for attr in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
            rfonts.attrib.pop(qn('w:'+attr),None)
for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):border.set(qn('w:val'),'nil')
doc.core_properties.title='Основная серия ByteTrack: результаты и анализ'
doc.core_properties.author=''
root=html.fromstring((folder/'report.html').read_text())
fig=0
for node in root.find('body'):
    tag=node.tag
    if tag=='h1':
        doc.add_paragraph('Основная серия ByteTrack',style='Title')
        doc.add_paragraph('Результаты эксперимента на 60 видео UA-DETRAC. 3 декабря 2026 г.')
    elif tag=='h2':
        paragraph=doc.add_paragraph(node.text_content(),style='Heading 1')
        if node.text_content().startswith('Ошибки:') or node.text_content() in ['Проверки гипотез','Разбор сильного ухудшения MVI_39811','Как читать таблицы ошибок']:
            paragraph.paragraph_format.page_break_before=True
    elif tag=='p':
        text=node.text_content()
        if text.startswith('Запуск: .venv/bin/python analyze_main.py.'):
            text='Повторение расчётов: .venv/bin/python analyze_main.py. Таблицы, интервалы, проверки гипотез и паспорта сохранены в analysis/. Дополнительные проверки: audit_main_outputs.py и explore_main_results.py. Исходные результаты и научный протокол сохранены.'
        doc.add_paragraph(text)
    elif tag=='table':
        trs=node.findall('tr');table=doc.add_table(rows=0,cols=len(trs[0].getchildren()));table.autofit=True
        for i,tr in enumerate(trs):
            cells=table.add_row().cells
            for j,cellnode in enumerate(tr):
                cells[j].text=cellnode.text_content()
                for paragraph in cells[j].paragraphs:
                    paragraph.paragraph_format.space_after=Pt(4)
                    for run in paragraph.runs:run.font.size=Pt(10)
                tcPr=cells[j]._tc.get_or_add_tcPr();borders=OxmlElement('w:tcBorders')
                for side in ['top','left','bottom','right']:
                    line=OxmlElement('w:'+side);line.set(qn('w:val'),'single');line.set(qn('w:sz'),'4');line.set(qn('w:color'),'D9D9D9');borders.append(line)
                tcPr.append(borders)
                if i==0:
                    shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E9EDF1');tcPr.append(shade)
                    for run in cells[j].paragraphs[0].runs:run.bold=True
            no=OxmlElement('w:cantSplit');table.rows[-1]._tr.get_or_add_trPr().append(no)
            if i==0:
                rep=OxmlElement('w:tblHeader');table.rows[0]._tr.get_or_add_trPr().append(rep)
        doc.add_paragraph()
    elif tag=='img':
        fig+=1
        caption={'quality_loss.png':'Потери HOTA и 95% интервалы bootstrap по видео.', 'quality_components.png':'HOTA и компоненты DetA, AssA по группам плотности.', 'density_k5.png':'Потери HOTA при k=5 и непрерывная плотность.', 'tradeoff.png':'Связь ускорения и потерь качества; подписи обозначают k.', 'speedup.png':'Ускорение полного пайплайна на CPU.','example_frames.png':'MVI_39811: GT зелёным, сохранённый результат трекера красным.'}[node.get('src')]
        para=doc.add_paragraph(f'Рисунок {fig}. {caption}',style='Caption');para.paragraph_format.keep_with_next=True
        doc.add_picture(str(folder/node.get('src')),width=Inches(6.5))
f=section.footer.paragraphs[0];f.alignment=2
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');f._p.append(field)
path=ROOT/'documents/Результаты основной серии ByteTrack.docx';doc.save(path);print(path)
