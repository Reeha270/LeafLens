from pathlib import Path
import streamlit as st
import numpy as np
from PIL import Image, ImageOps

st.set_page_config(page_title='LeafLens', page_icon='🌿', layout='wide')
st.markdown('''<style>
.stApp {background:linear-gradient(125deg,#f7faf3,#e5f1e4);}
.block-container {max-width:1100px;padding-top:2rem;}
.hero {background:#174b38;color:#fff;padding:32px;border-radius:24px;margin-bottom:24px;}
.hero h1 {color:#fff;font-size:3rem;margin:0;}.hero p {color:#dcebdc;}
[data-testid="stVerticalBlockBorderWrapper"] {background:#fff;border-radius:18px;}
</style><div class="hero"><small>🌿 LEAF HEALTH / AI LAB</small><h1>LeafLens</h1><p>Plant Leaf Disease Detection · CNN + TensorFlow</p><p>Tomato • Potato • Bell pepper</p></div>''',unsafe_allow_html=True)

ROOT=Path(__file__).resolve().parent
REPO='Nefflymicn/PlantVillage-plant-disease-detection'
SUPPORTED={'Tomato':'Tomato','Potato':'Potato','Pepper,_bell':'Bell pepper'}
CARE={
'healthy':('No visible disease pattern identified by the model.','Monitor regularly; maintain suitable watering, drainage and airflow.'),
'bacterial spot':('Bacterial infection associated with dark leaf spots.','Avoid overhead watering, use clean tools and seek local agricultural advice.'),
'early blight':('Fungal disease often associated with concentric brown spots.','Remove affected plant debris, rotate crops and improve airflow.'),
'late blight':('Disease associated with water-soaked lesions and rapid decline.','Keep foliage dry, separate affected plants and consult an agricultural specialist promptly.'),
'leaf mold':('Fungal disease associated with yellow patches and mold on leaf undersides.','Improve ventilation and reduce prolonged leaf moisture.'),
'septoria leaf spot':('Fungal disease associated with small circular spots.','Remove affected debris, mulch soil and avoid splashing water onto leaves.'),
'spider mites two-spotted spider mite':('Mite infestation associated with stippling and sometimes fine webbing.','Inspect leaf undersides, separate affected plants and seek pest-management advice.'),
'target spot':('Fungal disease associated with brown, sometimes ringed lesions.','Improve airflow, remove affected debris and avoid wet foliage.'),
'tomato yellow leaf curl virus':('Viral disease associated with curled yellow leaves and stunting.','Use healthy seedlings, monitor whiteflies and consult local crop specialists.'),
'tomato mosaic virus':('Viral disease associated with mottled leaves and distorted growth.','Use clean tools, avoid handling healthy plants after affected ones and seek expert advice.')}

@st.cache_resource(show_spinner=False)
def load_assets():
    import tensorflow as tf
    from huggingface_hub import hf_hub_download
    model_path=hf_hub_download(REPO,'plant_disease_efficientnet.keras')
    label_path=hf_hub_download(REPO,'class_names.txt')
    labels={int(line.split(':',1)[0]):line.split(':',1)[1].strip() for line in Path(label_path).read_text().splitlines() if ':' in line}
    model=tf.keras.models.load_model(model_path,compile=False,safe_mode=True)
    if set(labels)!=set(range(38)) or model.output_shape[-1]!=38:
        raise ValueError('Model and label mapping do not match.')
    return model,labels

def predict(image,model):
    from tensorflow.keras.applications.efficientnet import preprocess_input
    h,w=model.input_shape[1:3]
    x=np.asarray(image.resize((w,h),Image.Resampling.NEAREST),dtype=np.float32)[None,...]
    p=np.asarray(model.predict(preprocess_input(x),verbose=0)[0],dtype=float)
    if p.shape!=(38,) or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1,atol=.01):
        raise ValueError('Unexpected model output; expected 38 probabilities.')
    return p

left,right=st.columns([1,1],gap='large')
with left:
    st.subheader('01 · Upload a leaf')
    st.write('Choose a clear photograph of a single tomato, potato or bell pepper leaf.')
    uploaded=st.file_uploader('Leaf photograph',type=['jpg','jpeg','png'])
    image=None
    if uploaded:
        try:
            image=ImageOps.exif_transpose(Image.open(uploaded)).convert('RGB')
            st.image(image,caption='Uploaded leaf',use_container_width=True)
        except Exception:
            st.error('This image could not be opened. Try another file.')
    run=st.button('Analyze leaf',type='primary',disabled=image is None,use_container_width=True)
with right:
    st.subheader('02 · Leaf health report')
    if not run:
        st.info('Upload a leaf and select Analyze leaf to see your report.')
    else:
        try:
            with st.spinner('Loading CNN and analyzing image. First use downloads the model (~39 MB).'):
                model,labels=load_assets()
                p=predict(image,model)
            idx=int(np.argmax(p)); crop,disease=labels[idx].split('___',1)
            disease=disease.replace('_',' ').strip(); confidence=float(p[idx])
            if crop not in SUPPORTED:
                st.warning('The model predicts a crop outside the three supported species. Try a supported leaf.')
            else:
                st.caption(SUPPORTED[crop]+' · MODEL PREDICTION')
                st.title(disease.title())
                st.metric('Model confidence',f'{confidence:.1%}')
                st.progress(confidence)
                if confidence<.70: st.warning('Low confidence: try a clearer photo or seek expert confirmation.')
                elif disease.lower()=='healthy': st.success('Healthy class predicted')
                else: st.warning('Possible disease or pest damage')
                desc,care=CARE.get(disease.lower(),('A possible leaf health issue.','Seek local agricultural advice.'))
                st.markdown('**About this condition**'); st.write(desc)
                st.markdown('**Prevention and care**'); st.write(care)
                with st.expander('Top model predictions'):
                    for i in np.argsort(p)[-3:][::-1]:
                        st.write(f'{labels[int(i)].replace("___"," / ").replace("_"," ")}: {p[i]:.1%}')
        except Exception as e:
            st.error('Analysis could not run. Check internet access and TensorFlow installation.')
            st.code(str(e))
st.divider()
st.caption('Educational prototype. Confidence is not measured accuracy. Non-leaf images and field conditions may produce incorrect predictions. Confirm crop health with an expert.')
with st.expander('About the AI model'):
    st.write('Pretrained EfficientNet CNN, trained on PlantVillage, with 38 output classes. LeafLens reports only tomato, potato and bell pepper predictions. No model training was performed for this application.')
    st.markdown('[Model source and license](https://huggingface.co/Nefflymicn/PlantVillage-plant-disease-detection) · [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset)')
