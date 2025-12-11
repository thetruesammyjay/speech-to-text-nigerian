# Speech-to-Text System for Nigerian Languages

A hybrid automatic speech recognition system leveraging Support Vector Machines and neural architectures for low-resource Nigerian languages including Igbo, Yoruba, Hausa, and Nigerian Pidgin.

## Project Overview

This research project addresses the critical gap in speech recognition technology for Nigerian languages, where conventional deep learning approaches face significant limitations due to insufficient training data. By employing a hybrid architecture that combines the efficiency of Support Vector Machines with selective neural network components, this system delivers practical speech recognition capabilities optimized for resource-constrained environments.

### Research Context

While modern ASR systems predominantly utilize Transformer-based architectures and end-to-end deep learning models trained on massive datasets, these approaches remain inaccessible for most African languages. The NaijaVoices dataset, comprising 1,867 hours of speech data across three major Nigerian languages, represents a substantial advancement but remains modest compared to the tens of thousands of hours available for high-resource languages like English or Mandarin.

This project explores whether classical machine learning approaches, specifically Support Vector Machines, can deliver viable performance in low-resource scenarios while offering distinct advantages in computational efficiency, interpretability, and deployment feasibility on edge devices.

## Technical Architecture

### Core Components

**Feature Extraction Pipeline**
- Mel-Frequency Cepstral Coefficients (MFCC) extraction with 13-coefficient vectors
- Pitch and fundamental frequency analysis for tonal language processing
- Delta and delta-delta features for capturing temporal dynamics
- Voice Activity Detection (VAD) for preprocessing optimization

**Classification Framework**
- Multi-class SVM with Radial Basis Function (RBF) kernels
- One-vs-Rest strategy for phoneme classification
- Feature selection module using SVM-RFE for dimensionality reduction
- Lightweight recurrent layer for sequence modeling post-classification

**Hybrid Architecture**
- SVM-based acoustic modeling for phoneme recognition
- Minimal LSTM layer (64 units) for temporal sequence integration
- N-gram language model with domain-specific vocabulary
- Ensemble prediction aggregation mechanism

### Innovation Points

**Tonal Language Adaptation**
Nigerian languages exhibit complex tonal systems where pitch variations encode semantic meaning. The system implements specialized pitch tracking algorithms and tonal feature extraction methods to capture these distinctions, which are often lost in traditional MFCC representations.

**Code-Switching Detection**
Nigerian speakers frequently alternate between English, Pidgin, and indigenous languages within single utterances. The architecture includes a language identification module that segments audio streams and routes segments to appropriate language-specific models.

**Edge Optimization**
Model quantization and pruning techniques reduce the inference footprint to under 50MB, enabling deployment on mobile devices and embedded systems without cloud connectivity requirements. This addresses the reality of limited internet penetration in many Nigerian regions.

**Domain Specialization**
Pre-configured vocabularies and language models for specific Nigerian contexts including medical terminology (for telemedicine applications), legal proceedings (for court transcription), and educational content (for e-learning platforms).

## Datasets

### Primary Training Data

**NaijaVoices Dataset**
- 1,867 hours of annotated speech across Hausa, Igbo, and Yoruba
- 5,000+ unique speakers with demographic diversity
- Available via Hugging Face and Lanfrica platforms
- Utilized for primary acoustic model training

**Nigerian Common Voice**
- 158 hours across English, Hausa, Igbo, and Yoruba
- Community-contributed recordings with varied acoustic conditions
- Includes accent and locale metadata
- Used for accent adaptation and evaluation

**Supplementary Corpora**
- Custom-collected domain-specific datasets for medical and legal terminology
- Nigerian Pidgin recordings (self-curated due to limited existing resources)
- Synthesized data using text-to-speech systems for data augmentation

### Data Preprocessing

Audio normalization to 16kHz sampling rate, silence removal using energy-based VAD, segmentation into utterances with speaker diarization, and phonetic alignment using Montreal Forced Aligner adapted for Nigerian languages.

## Performance Metrics

### Evaluation Framework

**Word Error Rate (WER)**
Primary metric for transcription accuracy, calculated across test sets representing diverse acoustic conditions and speaker demographics.

**Character Error Rate (CER)**
Secondary metric particularly relevant for morphologically complex words in Nigerian languages.

**Real-Time Factor (RTF)**
Computational efficiency measured as processing time divided by audio duration. Target RTF < 0.3 for real-time applications on mobile devices.

**Phoneme Recognition Accuracy**
Granular assessment of acoustic model performance at the phonetic level.

### Baseline Comparisons

Benchmarked against fine-tuned Whisper, MMS (Massively Multilingual Speech), and XLSR models on identical test sets. Expected performance trade-offs: 15-25% higher WER than state-of-the-art deep learning models, but 10-20x faster inference on mobile hardware and 5-8x smaller model size.

## Nigerian Market Applications

### Healthcare

**Telemedicine Transcription**
Real-time transcription of patient consultations in local languages, enabling digital health record creation in regions with limited literacy. Integration with USSD-based systems for feature phone accessibility.

**Medical Dictation**
Hands-free documentation for healthcare workers in under-resourced facilities, supporting multiple Nigerian languages and medical terminology.

### Legal Sector

**Court Proceedings Documentation**
Automated transcription of trials and hearings conducted in indigenous languages, addressing the backlog of untranscribed court records in Nigerian judicial system.

**Legal Research**
Conversion of recorded oral testimonies and traditional arbitration proceedings into searchable text databases.

### Education

**Lecture Transcription**
Automated note-taking for students in Nigerian universities and secondary schools, supporting inclusive education for hearing-impaired learners.

**Language Learning**
Pronunciation assessment tools for students learning Nigerian languages, comparing spoken input against native speaker models.

### Media and Broadcasting

**Content Accessibility**
Subtitle generation for Nigerian-language radio and video content, expanding audience reach and supporting hearing-impaired communities.

**News Monitoring**
Automated transcription of vernacular broadcasts for media monitoring services and content aggregation platforms.

## Technical Requirements

### Development Environment

```
Python >= 3.8
NumPy >= 1.21.0
scikit-learn >= 1.0.0
librosa >= 0.9.0
PyTorch >= 1.10.0 (for hybrid components)
transformers >= 4.20.0
datasets >= 2.0.0
soundfile >= 0.11.0
```

### Hardware Specifications

**Training Infrastructure**
- 16GB+ RAM for full dataset processing
- GPU recommended but not required (training feasible on CPU)
- 100GB+ storage for dataset caching

**Deployment Targets**
- Mobile devices: Android 8.0+, iOS 12.0+
- Minimum 2GB RAM, quad-core processor
- Embedded systems: Raspberry Pi 4 equivalent or higher

## Installation and Setup

### Repository Structure

```
speech-to-text-nigerian/
├── data/
│   ├── raw/                 # Original audio files
│   ├── processed/           # Preprocessed features
│   └── annotations/         # Transcription labels
├── models/
│   ├── svm/                 # Trained SVM classifiers
│   ├── hybrid/              # Neural components
│   └── language_models/     # N-gram LMs
├── src/
│   ├── preprocessing/       # Audio processing utilities
│   ├── features/            # Feature extraction
│   ├── training/            # Model training scripts
│   ├── inference/           # Inference pipeline
│   └── evaluation/          # Metrics and benchmarking
├── notebooks/               # Jupyter notebooks for analysis
├── configs/                 # Configuration files
└── tests/                   # Unit and integration tests
```

### Quick Start

```bash
# Clone repository
git clone https://github.com/thetruesammyjay/speech-to-text-nigerian.git
cd speech-to-text-nigerian

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download datasets
python scripts/download_datasets.py --languages igbo yoruba hausa

# Preprocess audio
python src/preprocessing/prepare_data.py --config configs/preprocess.yaml

# Train models
python src/training/train_svm.py --language igbo --config configs/train.yaml

# Run inference
python src/inference/transcribe.py --audio sample.wav --language igbo
```

## Implementation Roadmap

### Phase 1: Foundation (Months 1-2)
- Dataset acquisition and preprocessing pipeline development
- Baseline feature extraction implementation
- Initial SVM training for single language (Igbo)

### Phase 2: Core Development (Months 3-4)
- Multi-language model training and optimization
- Hybrid architecture integration
- Tonal feature extraction refinement

### Phase 3: Enhancement (Months 5-6)
- Code-switching detection implementation
- Domain-specific vocabulary integration
- Model compression and quantization

### Phase 4: Deployment (Months 7-8)
- Mobile application development
- Edge deployment optimization
- Performance benchmarking and validation

### Phase 5: Evaluation and Documentation (Months 9-10)
- Comprehensive testing across use cases
- User studies with Nigerian language speakers
- Academic publication preparation

## Research Contributions

This project advances automatic speech recognition research in several dimensions:

**Algorithmic Innovation**: Demonstrates viability of hybrid SVM-neural architectures for low-resource language ASR, challenging the prevailing assumption that large-scale deep learning represents the only path to effective speech recognition.

**Linguistic Coverage**: Expands ASR capabilities to four Nigerian languages representing over 100 million speakers, addressing a significant gap in language technology equity.

**Practical Deployment**: Establishes feasibility of on-device speech recognition in resource-constrained environments typical of developing economies, enabling applications previously impossible without reliable cloud connectivity.

**Domain Adaptation**: Develops methodologies for rapid domain specialization in low-resource scenarios, applicable beyond Nigerian languages to other underserved linguistic communities.

## Challenges and Limitations

### Data Scarcity
While NaijaVoices represents substantial progress, the dataset remains small compared to resources available for major world languages. Performance improvements may plateau without additional data collection efforts.

### Acoustic Variability
Nigerian languages exhibit significant dialectal variation. Models trained on standard varieties may struggle with regional accents, requiring careful evaluation of geographic coverage.

### Computational Constraints
The hybrid architecture balances performance and efficiency, but inherent trade-offs mean state-of-the-art accuracy remains unattainable. Applications must be selected where moderate WER is acceptable.

### Tonal Complexity
Accurate tonal recognition remains challenging even with specialized features. Tone errors can cause semantic confusion, requiring robust error correction strategies.

## Future Directions

**Expanded Language Coverage**: Extension to additional Nigerian languages including Fulfulde, Kanuri, Tiv, and Efik-Ibibio, alongside improved Pidgin support.

**Multimodal Integration**: Incorporation of visual speech recognition (lip reading) for noisy environments and applications supporting hearing-impaired users.

**Federated Learning**: Implementation of privacy-preserving distributed training allowing model improvement from user data without centralized data collection.

**Active Learning**: Development of mechanisms for continuous improvement through user corrections, prioritizing labeling efforts on most informative examples.

## Academic Context

**Federal University of Technology, Owerri**  
Department of Software Engineering  
Final Year Project | Academic Session 2025/2026

**Author**: Samuel Justin Ifiezibe 
**Supervisor**: [Supervisor Name]  
**Project Code**: [Course Code]

## Contributing

This project welcomes contributions from researchers and developers interested in African language technologies. Areas particularly suited for collaboration include:

- Collection of domain-specific training data
- Dialect-specific model variants
- Integration with Nigerian language processing tools
- Performance optimization for specific hardware platforms

## License

This project is released under the MIT License. See LICENSE file for details.

## Acknowledgments

This research builds upon datasets and tools developed by the African NLP community, including the Masakhane initiative, Lanfrica platform, and contributors to the NaijaVoices and Common Voice projects. Special recognition to the Federal University of Technology, Owerri for providing research infrastructure and academic support.

## Contact

For questions, collaboration inquiries, or access to trained models, contact:

**GitHub**: [@thetruesammyjay](https://github.com/thetruesammyjay)  
**Project Repository**: [Link to be updated upon publication]

## References

Key academic papers, datasets, and technical resources informing this research are documented in the `REFERENCES.md` file. Citations follow IEEE format for software engineering publications.
