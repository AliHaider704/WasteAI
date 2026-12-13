# File: scripts/build_clip_prompts.py
"""A40 (dev/server setup): encode SigLIP2/CLIP text prompts per category -> server/data/clip_text.json."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "server" / "data" / "clip_text.json"

PROMPTS = {
    "plastic_pet": [
        "this is a photo of a clear plastic water bottle",
        "this is a photo of a crushed transparent plastic soda bottle",
        "this is a photo of an empty plastic mineral water bottle",
        "this is a photo of a clear PET plastic beverage bottle",
        "this is a photo of a plastic juice bottle with a screw cap",
        "this is a photo of transparent disposable plastic drink bottles",
    ],
    "plastic_hdpe": [
        "this is a photo of an opaque white plastic milk jug",
        "this is a photo of a plastic laundry detergent bottle with handle",
        "this is a photo of a plastic shampoo bottle",
        "this is a photo of a thick colored HDPE plastic bottle for cleaning liquid",
        "this is a photo of a plastic bleach or soap container",
        "this is a photo of a rigid opaque plastic gallon jug",
    ],
    "plastic_pvc": [
        "this is a photo of a PVC plastic pipe",
        "this is a photo of grey or white rigid plumbing plastic tubing",
        "this is a photo of rigid blister pack PVC plastic packaging",
        "this is a photo of vinyl PVC plastic flooring or guttering scrap",
        "this is a photo of a plastic pipe fitting elbow joint",
        "this is a photo of rigid transparent PVC clamshell packaging",
    ],
    "plastic_ldpe": [
        "this is a photo of a thin crinkly plastic shopping bag",
        "this is a photo of crumpled clear plastic wrap or film",
        "this is a photo of a plastic grocery carrier bag",
        "this is a photo of bubble wrap plastic packaging",
        "this is a photo of a soft stretch plastic food bag",
        "this is a photo of a plastic trash bag or polythene film",
    ],
    "plastic_pp": [
        "this is a photo of a plastic food takeaway container with lid",
        "this is a photo of a plastic yogurt cup or butter tub",
        "this is a photo of plastic bottle caps",
        "this is a photo of a plastic drinking straw",
        "this is a photo of a microwaveable polypropylene food box",
        "this is a photo of a disposable plastic cup or cutlery",
    ],
    "plastic_ps": [
        "this is a photo of white styrofoam packaging foam",
        "this is a photo of a polystyrene foam food clamshell container",
        "this is a photo of a white foam coffee cup",
        "this is a photo of broken styrofoam insulation blocks",
        "this is a photo of a foam meat tray",
        "this is a photo of disposable white foam plates",
    ],
    "plastic_other": [
        "this is a photo of a hard polycarbonate reusable water bottle",
        "this is a photo of broken hard plastic household items or toys",
        "this is a photo of mixed multi-layer plastic snack wrapper",
        "this is a photo of a plastic bucket or crate",
        "this is a photo of compact discs or acrylic plastic scrap",
        "this is a photo of shiny foil-lined plastic chip bag",
    ],
    "plastic_unknown": [
        "this is a photo of an unlabeled plastic item",
        "this is a photo of miscellaneous plastic packaging waste",
        "this is a photo of a plastic container or jar",
        "this is a photo of discarded plastic household objects",
        "this is a photo of generic plastic trash",
        "this is a photo of broken plastic piece",
    ],
    "paper": [
        "this is a photo of old newspapers",
        "this is a photo of crumpled white office paper sheets",
        "this is a photo of magazines and printed paper pages",
        "this is a photo of paper envelopes and notebooks",
        "this is a photo of torn brown kraft paper bag",
        "this is a photo of shredded waste paper",
    ],
    "cardboard": [
        "this is a photo of a flattened brown corrugated cardboard box",
        "this is a photo of shipping cardboard boxes",
        "this is a photo of torn corrugated cardboard packaging",
        "this is a photo of cardboard egg carton or cereal box",
        "this is a photo of folded brown cardboard",
        "this is a photo of dry paperboard delivery box",
    ],
    "carton_beverage": [
        "this is a photo of a milk carton tetra pak",
        "this is a photo of a juice beverage carton box",
        "this is a photo of an aseptic drink carton with plastic cap",
        "this is a photo of a liquid food paperboard carton",
        "this is a photo of an empty milk or cream tetra pak carton",
        "this is a photo of a rectangular fruit juice carton",
    ],
    "glass": [
        "this is a photo of an empty glass bottle",
        "this is a photo of a clear or green glass jar",
        "this is a photo of broken glass shards or bottles",
        "this is a photo of a glass jam or sauce jar",
        "this is a photo of a glass beverage bottle",
        "this is a photo of brown amber glass bottle",
    ],
    "metal_aluminum": [
        "this is a photo of a crushed aluminum soda can",
        "this is a photo of an empty aluminum beverage can",
        "this is a photo of crumpled aluminum kitchen foil",
        "this is a photo of a foil food takeaway tray",
        "this is a photo of aluminum drink cans",
        "this is a photo of shiny aluminum aerosol or energy drink can",
    ],
    "metal_steel": [
        "this is a photo of an empty steel tin food can",
        "this is a photo of a metal soup or vegetable tin can",
        "this is a photo of a rusty steel metal can",
        "this is a photo of metal jar lids and bottle caps",
        "this is a photo of a tin canned food container",
        "this is a photo of corrugated steel or iron scrap",
    ],
    "metal_other": [
        "this is a photo of scrap metal pieces and pipes",
        "this is a photo of copper wires or brass metal fittings",
        "this is a photo of old metal cooking pots and pans",
        "this is a photo of rusty metal tools nails and screws",
        "this is a photo of stainless steel cutlery or kitchenware",
        "this is a photo of assorted metal hardware scrap",
    ],
    "organic_food": [
        "this is a photo of a loaf of bread or sliced bread",
        "this is a photo of fresh bakery bread pastries and cooked meals",
        "this is a photo of leftover food dishes rice meat and vegetables",
        "this is a photo of banana peels apple cores and fruit waste",
        "this is a photo of food scraps vegetable trimmings and kitchen compost",
        "this is a photo of coffee grounds eggshells and stale baked goods",
    ],
    "organic_garden": [
        "this is a photo of dry fallen tree leaves and garden waste",
        "this is a photo of cut grass clippings and yard trimmings",
        "this is a photo of tree branches twigs and prunings",
        "this is a photo of wilted garden plants and weeds",
        "this is a photo of palm fronds and hedge clippings",
        "this is a photo of dead flowers and soil yard debris",
    ],
    "ewaste_small": [
        "this is a photo of an old broken smartphone",
        "this is a photo of tangled USB charging cables and power adapters",
        "this is a photo of old computer mouse keyboard or headphones",
        "this is a photo of a circuit board and electronic gadgets",
        "this is a photo of a broken remote control or power bank",
        "this is a photo of small discarded electronics and wires",
    ],
    "ewaste_large": [
        "this is a photo of a broken television or computer monitor",
        "this is a photo of an old discarded washing machine or refrigerator",
        "this is a photo of a broken microwave oven or vacuum cleaner",
        "this is a photo of an old desktop computer tower or printer",
        "this is a photo of a discarded air conditioner or large appliance",
        "this is a photo of broken large household electrical appliance",
    ],
    "battery": [
        "this is a photo of used AA and AAA alkaline batteries",
        "this is a photo of old lithium ion batteries and battery packs",
        "this is a photo of a discarded 9V battery or button cell",
        "this is a photo of a swollen phone battery or laptop battery",
        "this is a photo of an old car lead acid battery",
        "this is a photo of household dry cell batteries",
    ],
    "textile": [
        "this is a photo of old discarded clothes and shirts",
        "this is a photo of worn out shoes and sneakers",
        "this is a photo of torn fabric rags and towels",
        "this is a photo of a pile of used clothing and jeans",
        "this is a photo of old bedsheets blankets or curtains",
        "this is a photo of discarded textile garments",
    ],
    "hazardous_chemical": [
        "this is a photo of an old metal paint can with paint residue",
        "this is a photo of a pesticide or bleach chemical bottle",
        "this is a photo of motor oil bottle or chemical solvent container",
        "this is a photo of aerosol spray paint cans",
        "this is a photo of hazardous household chemical cleaning bottles",
        "this is a photo of toxic chemical container with warning label",
    ],
    "medical": [
        "this is a photo of a black or blue disposable surgical face mask with ear loops",
        "this is a photo of the white inside of a black or blue disposable face mask",
        "this is a photo of a clear plastic disposable medical syringe and hypodermic needle",
        "this is a photo of used medical syringes, needles, and injection supplies",
        "this is a photo of empty pill blister packs, medicine vials, and pharmacy waste",
        "this is a photo of medical bandages, gauze, and clinical sharps waste",
    ],
    "wood": [
        "this is a photo of discarded wooden planks and lumber",
        "this is a photo of a broken wooden pallet or crate",
        "this is a photo of broken wooden chair or furniture scrap",
        "this is a photo of plywood sheets and sawdust timber",
        "this is a photo of painted or treated scrap wood boards",
        "this is a photo of wooden sticks and timber waste",
    ],
    "construction": [
        "this is a photo of concrete rubble and broken bricks",
        "this is a photo of broken ceramic tiles and porcelain",
        "this is a photo of construction debris cement and stones",
        "this is a photo of broken drywall gypsum board and mortar",
        "this is a photo of demolition waste bricks and gravel",
        "this is a photo of shattered ceramic mug or porcelain plate",
    ],
    "general_residual": [
        "this is a photo of mixed household garbage in a trash bag",
        "this is a photo of a greasy stained pizza box with food oil",
        "this is a photo of used baby diapers or sanitary pads",
        "this is a photo of cigarette butts and ash",
        "this is a photo of dirty wet tissues paper napkins and dust",
        "this is a photo of non-recyclable general household trash",
    ],
}


def encode(session, tok, texts: list[str], eos_id: int | None) -> np.ndarray:
    in_names = [i.name for i in session.get_inputs()]
    encs = tok.encode_batch(texts)
    ids_list, mask_list = [], []
    for e in encs:
        ids = list(e.ids)
        if eos_id is not None and eos_id not in ids:
            ids[-1] = eos_id
        ids_list.append(ids)
        mask_list.append(list(e.attention_mask))
    feed = {"input_ids": np.asarray(ids_list, dtype=np.int64)}
    if "attention_mask" in in_names:
        feed["attention_mask"] = np.asarray(mask_list, dtype=np.int64)
    outs = session.run(None, feed)
    # Prefer 2D pooled output
    vec = next(
        (np.asarray(o, dtype=np.float32) for o in outs if np.asarray(o).ndim == 2),
        np.asarray(outs[0], dtype=np.float32),
    )
    return vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--text-model", required=True, type=Path)
    ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--model-name", default="onnx-community/siglip2-so400m-patch14-384-ONNX")
    ap.add_argument("--context", type=int, default=64)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    import onnxruntime as ort
    from tokenizers import Tokenizer

    cats_json = json.loads((ROOT / "contract" / "categories.json").read_text("utf-8"))
    wanted = {c["id"] for c in cats_json["categories"]}
    if wanted != set(PROMPTS):
        print("FAIL: prompts do not match categories:", sorted(wanted ^ set(PROMPTS)))
        return 1
    tok = Tokenizer.from_file(str(a.tokenizer))
    tok.enable_padding(length=a.context)
    tok.enable_truncation(a.context)
    eos_id = tok.token_to_id("<eos>") or tok.token_to_id("<|endoftext|>")
    print("Tokenizer sample ids:", tok.encode(PROMPTS["plastic_pet"][0]).ids[:16], "eos_id:", eos_id)
    sess = ort.InferenceSession(str(a.text_model), providers=["CPUExecutionProvider"])
    cats = {}
    for cid, texts in sorted(PROMPTS.items()):
        v = encode(sess, tok, texts, eos_id).mean(axis=0)
        cats[cid] = [round(float(x), 6) for x in v / (np.linalg.norm(v) + 1e-12)]
    try:
        rel_path = a.out.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        rel_path = a.out.name
    a.out.write_text(json.dumps({"_path": rel_path, "model": a.model_name,
                                 "categories": cats}) + "\n", "utf-8")
    print(f"wrote {len(cats)} category vectors (dim {len(next(iter(cats.values())))}) -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
