import hashlib
import streamlit as st
from medvision.pipeline import Orchestrator, DISCLAIMER
from medvision.pdf_report import create_pdf
from medvision.reasoning import BAND_NOTE

st.set_page_config(page_title='MedVision AI',page_icon='🩻',layout='wide')
st.title('MedVision AI')
st.caption('Neuro-symbolic workflow | DenseNet121 perception · propositional reasoning · Grad-CAM')
st.warning(DISCLAIMER)

@st.cache_resource
def load_pipeline():
    return Orchestrator()

with st.sidebar:
    st.header('Workflow')
    st.markdown('1. Preprocessing\n2. Neural perception\n3. Knowledge base + forward chaining\n4. Action selection + Grad-CAM\n5. Research report')
    st.caption('Knowledge-based, goal-based agent. Fixed workflow rules, not autonomous clinical diagnosis. Pretrained weights reused.')
    st.caption('Use authorized, de-identified frontal chest X-rays only. The app checks file structure, not clinical image type or quality.')

file = st.file_uploader('Upload a sample frontal chest X-ray',type=['jpg','jpeg','png'])
if file is None:
    st.session_state.pop('result',None)
    st.session_state.pop('image_key',None)
    st.info('Select a JPEG or PNG to begin.')
else:
    data = file.getvalue()
    key = (file.name,hashlib.sha256(data).hexdigest())
    if st.session_state.get('image_key') != key:
        st.session_state.pop('result',None)
        st.session_state['image_key'] = key
    confirmed = st.checkbox('I confirm this is an authorized, de-identified frontal chest radiograph.',
                            key='confirm_'+key[1])
    if not confirmed:
        st.session_state.pop('result', None)
    if st.button('Analyse X-ray',type='primary'):
        st.session_state.pop('result',None)
        try:
            with st.spinner('Running perception and symbolic reasoning…'):
                st.session_state['result'] = load_pipeline().run(data,file.name,confirmed_xray=confirmed)
        except Exception as error:
            st.error(f'Analysis failed: {error}')
    result = st.session_state.get('result')
    if result:
        reasoning = result['reasoning']
        report = result['report']
        if reasoning['request_new_image']:
            st.error(reasoning['conclusion'])
        else:
            if reasoning['withheld']:
                st.warning('Final assessment withheld. This is NOT a normal result.')
            if reasoning['mark_for_review']:
                st.warning('Experimental workflow review rule triggered; not a validated uncertainty estimate.')
            st.caption(BAND_NOTE)
            a,b,c = st.columns(3)
            a.metric('AI-flagged',len(reasoning['strong']))
            b.metric('Requires review',len(reasoning['borderline']))
            c.metric('Not flagged',len(reasoning['below']))
            st.caption(f"{len(reasoning['strong'])+len(reasoning['borderline'])} findings at/above 0.50. These are display categories, not diagnoses.")
            st.subheader('Model input and explanation')
            images = [('Model input (224 × 224)',result['image'].model_view)]
            images += [('Grad-CAM: '+label.replace('_',' '), img) for label,img in reasoning['heatmaps'].items()]
            for column,(caption,img) in zip(st.columns(len(images)),images):
                column.image(img,caption=caption,use_container_width=True)
            if not reasoning['heatmaps']:
                st.info('No Grad-CAM available or selected by the workflow.')
            if reasoning['skipped']:
                st.caption('Grad-CAM cap skipped: '+', '.join(reasoning['skipped']))
            st.caption('Attribution shows model influence, not a validated lesion location.')
            for warning in result['warnings']:
                st.warning(warning)
            st.subheader('Model findings')
            for label,score,tier in reasoning['tiers']:
                st.progress(score,text=f'{label.replace("_"," ")} — {score:.4f} | {tier}')
            st.subheader('AI conclusion')
            st.write(reasoning['conclusion'])
            st.caption('AI-only analysis. Not reviewed by a radiologist.')
        with st.expander('Reasoning trace',expanded=reasoning['request_new_image']):
            for line in reasoning['trace']:
                st.text(line)
            st.caption('Final working-memory facts')
            st.code('\n'.join(reasoning['facts']),language=None)
        if not reasoning['request_new_image']:
            st.subheader('Research report')
            with st.expander('Optional clinical information (not used for inference)'):
                clinical_info = {key: st.text_input(label,max_chars=120,key=key+'_'+str(st.session_state['image_key']))
                                 for key,label in [('indication','Indication'),('history','History'),('prior_studies','Prior studies')]}
            try:
                st.download_button('Download PDF report',create_pdf(result,clinical_info=clinical_info),
                                   file_name='medvision_report.pdf',mime='application/pdf')
            except Exception as error:
                st.error(f'PDF generation failed: {error}')
