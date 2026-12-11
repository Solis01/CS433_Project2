**Project:** Knowledge Distillation / Mixture of Expert for Speech Enhancement

**Description:** Deep learning-based speech enhancement models often perform well for neurotypical speakers but struggle to generalize to pathological speakers due to differences in their acoustic characteristics. This project investigates whether knowledge distillation and/or Mixture of Expert can help bridge this generalization gap. Students will explore different training strategies, gradually introducing more challenging speech samples, noise conditions, and pathological voice characteristics. The objective is to improve denoising performance on pathological speech while maintaining robustness across different speakers and noise conditions.

**Literature**:

* [https\://par.nsf.gov/servlets/purl/10496838](https://par.nsf.gov/servlets/purl/10496838)

   → A good paper that clearly explains knowledge distillation for speech enhancement

* [https\://arxiv.org/pdf/2005.08128](https://arxiv.org/pdf/2005.08128)

   → A good paper that clearly explains mixture of local experts for speech enhancement

* [https\://arxiv.org/pdf/2105.03542](https://arxiv.org/pdf/2105.03542)

**Dataset**:

Clean speech:

PVQD segmented in sentences, will provide to you via switch drive  
 Official description [https\://voicefoundation.org/health-science/videos-education/pvqd/](https://voicefoundation.org/health-science/videos-education/pvqd/), feel free to check it out already to have an idea of the data, no need to understand all the ratings, you will use my manually segmented sentences. [6sentences](https://drive.google.com/drive/folders/1IFUJmlCWf_mt2cE_J5hXkwUd2bWHFFJ-?usp=drive_link)

Noise: (3 options)

Chime3 [https\://www\.chimechallenge.org/datasets/chime3noise](https://www.chimechallenge.org/datasets/chime3noise) 

WHAM\! [http\://wham.whisper.ai/](http://wham.whisper.ai/)

DEMAND [https\://dcase-repo.github.io/dcase\_datalist/datasets/scenes/demand.html](https://dcase-repo.github.io/dcase_datalist/datasets/scenes/demand.html) (This noise dataset gives you possibility to identify the noise types)

Noisy data: 

Healthy noisy\_clean pair: VoiceBank-Demand (VBDMD) [https\://datashare.ed.ac.uk/items/6ed35425-bf14-4d2b-93a1-0a4984952757](https://datashare.ed.ac.uk/items/6ed35425-bf14-4d2b-93a1-0a4984952757) 

I will provide you python script how to combine the clean speech and noise to create noisy data[code](https://drive.google.com/drive/folders/11jWF6Mi7k_ZiFecrEKm_wPJfQImr07Yy?usp=sharing)**/preprocessing check slurm\_create\_data.sh**   
**PVQD\_Chime Clean-Noisy pair [pvqd\_enh\_chime](https://drive.google.com/drive/folders/1U3WAGC2thO6DH8oZRuQnYJdIKGmpsLMr?usp=sharing)**

**pvqd\_enh\_chime/Ratings Spreadsheets for metadata and different ratings that could be useful. If you only need gender and age, refer to Demographics.xlsx** (“BL” stands for baseline, so all speakers are healthy, for the rest, refer to the diagnosis column)

**(side note 1: if you want to combine other clean speech and noise, feel free to do so. In create\_data\_noisetype\_name.py you could change enh\_params for different noise level, corruption-per-sample for multiple noisy using the same clean speech, etc.)**

**(side note 2: Using an alternative speech dataset should not introduce significant difficulties, as the Python script can be executed directly once the required environment paths have been properly configured. However, substituting the noise dataset may affect the metadata associated with the generated noisy audio files. The noise type may not always be identifiable or preserved in the output filenames, since some noise recordings do not provide sufficient information about their recording environments.)**

**If you are curious and want to listen to some samples, it is highly recommended to turn down the volume\!\!\!\!\!\!\!\! Different files are of different loudness, and some are quite extreme.**

**Speech Enhancement mode**l:

Code for a SE model will be provided. It is a predictive model, with U-Net architecture. “CR” model in this paper [https\://arxiv.org/pdf/2509.18890](https://arxiv.org/pdf/2509.18890), we will provide checkpoints

Ideally, you should use this model as teacher model (for KD), or as baseline called Generalists (for MoE). If not, we should discuss about what SE model to use :)

**What has been done**:

Personally, I have tried MoE for speech enhancement on some dataset. However, due to data licencing issue, you will not use the same dataset as I did before.

**Suggestion of first steps**:

* Check the suggested paper and get familiar with the concepts in Knowledge distillation and Mixture of Experts  
* Check the suggested paper and get familiar with SE, feel free to let me know if there is any questions, confusions, or just something that you want to know


Code: [code](https://drive.google.com/drive/folders/11jWF6Mi7k_ZiFecrEKm_wPJfQImr07Yy?usp=sharing)  
Here are the necessary files. 

- Check slurm\_train\_pred.sh to direct you what python files to run, when you want to train the speech enhancement model from scratch  
- Check slurm\_finetune\_pred.sh for finetuning from a checkpoint  
- Check slurm\_enh.sh for testing

Note: you need to figure out the paths

Environment and data (clean, and noisy) will be provided by Fri. 20

Plan A: I will update a cleaned up version of environments, could try on Colab

Plan B: Use this github [https\://github.com/sp-uhh/storm/tree/master](https://github.com/sp-uhh/storm/tree/master), refer to the check point WSJ0-Chime3 in NCSN++M (This is the same model as I proposed above) [https\://drive.google.com/drive/folders/1ExFm97obaXTYFoBApWjbK\_ypxTP-Cgdq](https://drive.google.com/drive/folders/1ExFm97obaXTYFoBApWjbK_ypxTP-Cgdq)

**GPU:**   
Prof. Martin Jaggi said that you have access to gnoto, which should give you some GPU access. Otherwise Google seems to have some free colab GPU hours for students.  
Regarding scitas and RCP from EPFL, they are in contact, but can’t promise yet.

For evaluation: We have been using 4 metrics:  
ESTOI  (you can use the same as in the Github [https\://github.com/sp-uhh/storm/tree/master](https://github.com/sp-uhh/storm/tree/master))  
PESQC2 [https\://pypi.org/project/pesqc2/](https://pypi.org/project/pesqc2/)   
fwSSNR [https\://github.com/schmiph2/pysepm/blob/master/pysepm/qualityMeasures.py](https://github.com/schmiph2/pysepm/blob/master/pysepm/qualityMeasures.py)  pysepm.fwSNRseg(CleanSig\[i\],EnhancedSig\[i\],fs)  
SI-SDR (you can use the same as in the Github [https\://github.com/sp-uhh/storm/tree/master](https://github.com/sp-uhh/storm/tree/master))

**NEW\!**  
For data augmentation:  
[https\://arxiv.org/abs/2602.14671](https://arxiv.org/abs/2602.14671) 

Maybe another reference for KD:  
[https\://www\.isca-archive.org/interspeech\_2024/gholami24\_interspeech.html?utm\_source=chatgpt.com](https://www.isca-archive.org/interspeech_2024/gholami24_interspeech.html?utm_source=chatgpt.com) 

