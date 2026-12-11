# Video Summarization using Semantic Keyframe Extraction

Research implementation accompanying our IEEE ICUIS 2025 conference paper. A multimodal pipeline transforms educational videos into structured textual notes and selected visual diagrams using computer vision, speech recognition and language models.

**Paper:** [IEEE publication via DOI](https://doi.org/10.1109/ICUIS67429.2025.11380604)

## Methodology

```mermaid
flowchart TD
    A[Input video] --> B[OpenCV frame sampling]
    B --> C[SSIM redundancy filtering]
    C --> D[Custom YOLO diagram detection]
    D --> E[Crop and size filtering]
    E --> F[YOLOv8n person filtering]
    A --> G[FFmpeg audio extraction]
    G --> H[Noise reduction and resampling]
    H --> I[Whisper ASR]
    I --> J[BART text summarization]
    J --> K[Gemini structured notes]
    F --> L[Multimodal learning material]
    K --> L
```

## Key features

- Frame sampling at approximately 1 FPS and SSIM-based near-duplicate removal (0.90 threshold).
- Custom YOLO diagram localization and cropping (0.5 confidence threshold).
- COCO-pretrained YOLOv8n person filtering; an additional notebook explores person-size filtering.
- FFmpeg audio extraction, 16 kHz mono preprocessing and noise reduction.
- Whisper base speech recognition.
- BART-large-CNN abstractive summarization with Gemini-based formatting.
- Experimental evaluation code for semantic similarity, BERTScore and BLEU in the extended notebook.

## Research results

The paper presents qualitative examples including structured notes and selected diagrams from a lecture on PN junctions and semiconductor devices. The results illustrate preservation of concept-rich visuals and reduction of redundant frames. Consult the paper for its original figures and discussion. This repository does not claim independently reproduced metrics.

## Repository contents

- complete_project.ipynb — primary Colab pipeline.
- complete_project_with_person_size_detection.ipynb — extended experiment with person filtering and evaluation.
- gemini_summarizer.py — formatting helper, adapted to environment-based credentials.
- models/best.pt — supplied custom model checkpoint.
- models/best_alternate.pt — second supplied checkpoint; equivalence and training configuration unverified.
- requirements.txt — Python dependencies (not version-pinned).
- CITATION.cff — citation metadata.

## Run on Google Colab

1. Open the primary notebook in Google Colab and choose a GPU runtime.
2. Upload your own authorized video as input.mp4, plus models/best.pt and gemini_summarizer.py to /content.
3. Install the dependencies (including the Gemini SDK) and ensure the FFmpeg executable is available:

```python
!pip install -r /content/requirements.txt
```

Upload requirements.txt first. The notebooks also contain their original installation cells.

4. Set your Gemini API key in Colab Secrets under GEMINI_API_KEY. Set GEMINI_MODEL to an accessible model ID using your provider account, then load the configuration:

```python
import os
from google.colab import userdata
os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
os.environ["GEMINI_MODEL"] = userdata.get("GEMINI_MODEL")
```

Add both secrets first. Never commit credentials. The original formatting helper used an older model ID; this repository lets you select a currently accessible model instead.

5. Run the notebook cells. Outputs include final diagrams in /content/final_images and structured notes displayed in the notebook. Start each experiment with clean output folders to avoid mixing results.

Only load trusted model checkpoints. No training data, original lecture video, training script or fully pinned environment was included in the source archive. Inference requires model downloads and Gemini access, and the pipeline has not been rerun here.

## Publication and citation

P. V. Praneeth, Alamuri Maruthi Kaushik Reddy, Kona Harsha Vardhanu, Deepak Yadav K, N. Neelima, and Glace Varghese T., "Video Summarization using Semantic Keyframe Extraction," 2025 5th International Conference on Ubiquitous Computing and Intelligent Information Systems (ICUIS), pp. 59–66, 2025. doi: 10.1109/ICUIS67429.2025.11380604.

```bibtex
@inproceedings{praneeth2025semantic,
  author = {Praneeth, P. V. and Reddy, Alamuri Maruthi Kaushik and Vardhanu, Kona Harsha and {Deepak Yadav K} and Neelima, N. and {Glace Varghese T.}},
  title = {Video Summarization using Semantic Keyframe Extraction},
  booktitle = {2025 5th International Conference on Ubiquitous Computing and Intelligent Information Systems (ICUIS)},
  year = {2025},
  pages = {59--66},
  doi = {10.1109/ICUIS67429.2025.11380604}
}
```

Department of Electronics and Communication Engineering, Amrita School of Engineering, Bengaluru, Amrita Vishwa Vidyapeetham, India.

The published IEEE PDF is linked, not redistributed. Obtain team approval and verify checkpoint and dependency licensing before public release.
