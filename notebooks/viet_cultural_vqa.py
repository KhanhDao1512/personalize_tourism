"""Vietnamese Cultural VQA Dataset - HuggingFace Loading Script"""
import json
import os
import datasets
from datasets import Features, Value, Sequence, Image, ClassLabel

_CITATION = r"""\
@dataset{viet_cultural_vqa_2024,
  title={Vietnamese Cultural Visual Question Answering Dataset},
  author={VietMeAgent Team},
  year={2024},
  publisher={Hugging Face},
  howpublished={\url{https://huggingface.co/datasets/Dangindev/viet-cultural-vqa}},
  note={A comprehensive multimodal dataset for Vietnamese cultural heritage understanding}
}
"""

_DESCRIPTION = """\
Vietnamese Cultural VQA Dataset is a comprehensive multimodal dataset focusing on Vietnamese cultural heritage.
It contains 28,505 images across 12 cultural categories with 119,012 question-answer pairs in Vietnamese and English.
The dataset covers diverse aspects of Vietnamese culture including architecture, cuisine, traditional clothing,
landscapes, festivals, folk culture, traditional games, sports, handicrafts, musical instruments, daily life,
and transportation.
"""

_HOMEPAGE = "https://huggingface.co/datasets/Dangindev/viet-cultural-vqa"
_LICENSE = "Apache 2.0"

_CATEGORIES = [
    "am_thuc", "kien_truc", "phong_canh", "trang_phuc",
    "doi_song_hang_ngay", "van_hoa_dan_gian", "le_hoi",
    "tro_choi_dan_gian", "the_thao_truyen_thong",
    "thu_cong_my_nghe", "nhac_cu", "giao_thong"
]


class VietnameseCulturalVQAConfig(datasets.BuilderConfig):
    """BuilderConfig for Vietnamese Cultural VQA Dataset."""
    
    def __init__(self, **kwargs):
        super(VietnameseCulturalVQAConfig, self).__init__(**kwargs)


class VietnameseCulturalVQA(datasets.GeneratorBasedBuilder):
    """Vietnamese Cultural VQA Dataset"""
    
    VERSION = datasets.Version("1.0.0")
    
    BUILDER_CONFIGS = [
        VietnameseCulturalVQAConfig(
            name="default",
            version=VERSION,
            description="Full Vietnamese Cultural VQA dataset with all annotations",
        ),
    ]
    
    DEFAULT_CONFIG_NAME = "default"
    
    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=Features({
                "image_id": Value("string"),
                "image": Image(),
                "image_path": Value("string"),
                "category": ClassLabel(names=_CATEGORIES),
                "keyword": Value("string"),
                "image_analysis": {
                    "overall_description": Value("string"),
                    "main_objects": Sequence(Value("string")),
                    "visual_details": {
                        "colors": Sequence(Value("string")),
                        "materials": Sequence(Value("string")),
                        "composition": Value("string"),
                        "setting": Value("string"),
                        "cultural_identification": Value("string")
                    }
                },
                "cultural_context": {
                    "primary_cultural_objects": Sequence(Value("string")),
                    "cultural_category": Value("string"),
                    "regional_significance": Value("string"),
                    "historical_context": Value("string"),
                    "modern_relevance": Value("string")
                },
                "questions": Sequence({
                    "question_id": Value("int32"),
                    "question": Value("string"),
                    "answer": Value("string"),
                    "detailed_explanation": Value("string"),
                    "cultural_significance": Value("string"),
                    "difficulty": Value("string"),
                    "question_type": Value("string"),
                    "cognitive_level": Value("string"),
                    "additional_context": {
                        "origin": Value("string"),
                        "usage": Value("string"),
                        "symbolism": Value("string"),
                        "regional_variations": Value("string")
                    }
                })
            }),
            supervised_keys=None,
            homepage=_HOMEPAGE,
            license=_LICENSE,
            citation=_CITATION,
        )
    
    def _split_generators(self, dl_manager):
        """Returns SplitGenerators."""
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"filepath": "splits/train_data.json", "split": "train"},
            ),
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION,
                gen_kwargs={"filepath": "splits/val_data.json", "split": "validation"},
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"filepath": "splits/test_data.json", "split": "test"},
            ),
        ]
    
    def _generate_examples(self, filepath, split):
        """Yields examples."""
        # Read the JSON file
        with open(filepath, encoding="utf-8") as f:
            data = json.load(f)
        
        for idx, item in enumerate(data):
            image_path = item.get("image_path", "")
            
            # Handle image loading - try multiple paths
            image = None
            if os.path.exists(image_path):
                image = image_path
            else:
                # Try relative path from repo root
                repo_root = os.path.dirname(os.path.dirname(filepath))
                alt_path = os.path.join(repo_root, image_path)
                if os.path.exists(alt_path):
                    image = alt_path
            
            # Extract nested structures with defaults
            image_analysis = item.get("image_analysis", {})
            visual_details = image_analysis.get("visual_details", {})
            cultural_context = item.get("cultural_context", {})
            
            # Process questions
            questions = []
            for q in item.get("questions", []):
                add_ctx = q.get("additional_context", {})
                questions.append({
                    "question_id": q.get("question_id", 0),
                    "question": q.get("question", ""),
                    "answer": q.get("answer", ""),
                    "detailed_explanation": q.get("detailed_explanation", ""),
                    "cultural_significance": q.get("cultural_significance", ""),
                    "difficulty": q.get("difficulty", "medium"),
                    "question_type": q.get("question_type", ""),
                    "cognitive_level": q.get("cognitive_level", ""),
                    "additional_context": {
                        "origin": add_ctx.get("origin", ""),
                        "usage": add_ctx.get("usage", ""),
                        "symbolism": add_ctx.get("symbolism", ""),
                        "regional_variations": add_ctx.get("regional_variations", "")
                    }
                })
            
            yield idx, {
                "image_id": item.get("image_id", f"{split}_{idx}"),
                "image": image,
                "image_path": image_path,
                "category": item.get("category", "am_thuc"),
                "keyword": item.get("keyword", ""),
                "image_analysis": {
                    "overall_description": image_analysis.get("overall_description", ""),
                    "main_objects": image_analysis.get("main_objects", []),
                    "visual_details": {
                        "colors": visual_details.get("colors", []),
                        "materials": visual_details.get("materials", []),
                        "composition": visual_details.get("composition", ""),
                        "setting": visual_details.get("setting", ""),
                        "cultural_identification": visual_details.get("cultural_identification", "")
                    }
                },
                "cultural_context": {
                    "primary_cultural_objects": cultural_context.get("primary_cultural_objects", []),
                    "cultural_category": cultural_context.get("cultural_category", ""),
                    "regional_significance": cultural_context.get("regional_significance", ""),
                    "historical_context": cultural_context.get("historical_context", ""),
                    "modern_relevance": cultural_context.get("modern_relevance", "")
                },
                "questions": questions
            }

