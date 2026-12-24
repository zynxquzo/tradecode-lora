"""
data/processed/augmented.jsonl(원본+패러프레이징 증강본)을 instruction/input/output
포맷으로 변환하고, --code-length 자리(기본 6자리) HS코드 기준 stratified train/eval(80/20)
split을 수행하는 스크립트.

augmented.jsonl의 각 라인 형식(augment.py 출력):
  {"description": str, "hs_code": str(6자리), "confidence_basis": str, "is_augmented": bool}

eval 배정 원칙: 같은 원본에서 나온 레코드(원본 + 패러프레이징들)를 그룹으로 묶어
통째로 train 또는 eval 한쪽에만 배정하고(group split), eval로 뽑힌 그룹은 원본만
eval에 쓴다. 클래스 단위로만 나누고 그룹을 무시하면, eval 원본과 거의 같은 내용의
패러프레이징이 train에 남아 데이터 누수(near-duplicate leakage)가 생겨 지표가
실제보다 부풀려진다.

사용 예:
  python src/finetune/preprocess.py --input data/processed/augmented.jsonl \
      --output-dir data/processed
"""

import argparse
import json
import logging
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_CODE_LENGTH = 6


def load_augmented_records(path: Path) -> list[dict]:
    """augmented.jsonl을 로드하고, 같은 원본에서 나온 레코드끼리 묶는 _group_id를 매긴다.
    augment.py는 원본(is_augmented=False) 1건 뒤에 그 패러프레이징들을 곧바로 이어 쓰므로,
    파일 순서상 is_augmented=False가 나올 때마다 새 그룹이 시작된다고 볼 수 있다."""
    records = []
    group_id = -1
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not rec.get("is_augmented", False):
                group_id += 1
            rec["_group_id"] = group_id
            records.append(rec)
    return records


def normalize_hs_code(raw_code: str, code_length: int) -> str | None:
    """HS코드를 숫자만 남긴 code_length자리 문자열로 정규화. 유효하지 않으면 None."""
    if raw_code is None:
        return None
    digits = "".join(ch for ch in str(raw_code) if ch.isdigit())
    if len(digits) < code_length:
        return None
    return digits[:code_length]


def to_schema_record(
    description: str, hs_code: str, confidence_basis: str, code_length: int, simple_target: bool = False
) -> dict:
    """simple_target=True면 confidence_basis 없이 hs_code만 예측하도록 타깃을 단순화한다.
    실험 3에서 완전한 설정(균형 데이터 + LoRA 용량 확대)으로도 completion이 구두점
    반복으로 붕괴하는 게 "confidence_basis라는 복잡한 문자열까지 같이 배우려다
    학습 신호가 희석된 것"인지 확인하기 위한 진단용 옵션 (docs/04-comparison.md에서부터
    있었던 "스키마 형태는 배우지만 내용은 못 배운다" 가설과 직결)."""
    if simple_target:
        instruction = f"다음 상품설명에 해당하는 HS코드를 {code_length}자리까지 추천하세요."
        return {
            "instruction": instruction,
            "input": description.strip(),
            "output": {"hs_code": hs_code},
        }
    instruction = f"다음 상품설명에 해당하는 HS코드를 {code_length}자리까지 추천하고 근거를 설명하세요."
    return {
        "instruction": instruction,
        "input": description.strip(),
        "output": {
            "hs_code": hs_code,
            "confidence_basis": confidence_basis.strip() if confidence_basis else "",
        },
    }


def convert_records(
    raw_records: list[dict], code_length: int, simple_target: bool = False
) -> tuple[list[dict], int]:
    """augmented 레코드를 스키마 포맷으로 변환. is_augmented 플래그는 별도로 유지해
    split 단계에서 eval 우선순위 결정에 사용한다. (변환 결과, 스킵 개수) 반환."""
    converted = []
    skipped = 0
    for rec in raw_records:
        description = (rec.get("description") or "").strip()
        hs_code = normalize_hs_code(rec.get("hs_code"), code_length)
        if not description or not hs_code:
            skipped += 1
            continue
        schema_rec = to_schema_record(
            description, hs_code, rec.get("confidence_basis", ""), code_length, simple_target
        )
        schema_rec["_is_augmented"] = bool(rec.get("is_augmented", False))
        schema_rec["_group_id"] = rec["_group_id"]
        converted.append(schema_rec)
    return converted, skipped


def check_class_imbalance(records: list[dict], top_n: int = 10) -> Counter:
    """6자리 HS코드 기준 클래스 분포를 계산하고 쏠림을 로그로 출력."""
    counts = Counter(rec["output"]["hs_code"] for rec in records)
    total = sum(counts.values())
    logger.info("클래스(HS코드) 종류 수: %d, 전체 샘플 수: %d", len(counts), total)

    most_common = counts.most_common(top_n)
    logger.info("상위 %d개 HS코드 분포:", top_n)
    for code, cnt in most_common:
        logger.info("  %s: %d건 (%.1f%%)", code, cnt, 100 * cnt / total)

    if most_common:
        top_share = most_common[0][1] / total
        if top_share > 0.3:
            logger.warning(
                "클래스 불균형 경고: 최다 HS코드(%s)가 전체의 %.1f%%를 차지합니다.",
                most_common[0][0],
                100 * top_share,
            )

    # stratified_split은 레코드 수가 아니라 _group_id(원본 소스) 수가 1개인 클래스를
    # 통째로 train에 배정한다 — 원본 1건 + 패러프레이징 여러 건이라 레코드 수는
    # 1보다 커도 그룹은 1개뿐인 클래스도 여기 해당되므로, cnt==1이 아니라 그룹 수
    # 기준으로 세야 실제 split 결과와 맞는 경고가 나온다.
    groups_per_class: dict[str, set] = defaultdict(set)
    for rec in records:
        groups_per_class[rec["output"]["hs_code"]].add(rec["_group_id"])
    singleton_classes = [code for code, gids in groups_per_class.items() if len(gids) == 1]
    if singleton_classes:
        logger.warning(
            "원본 소스가 1개뿐인 HS코드가 %d개 있습니다. 해당 클래스는 train에만 배정됩니다.",
            len(singleton_classes),
        )
    return counts


def stratified_split(
    records: list[dict], eval_ratio: float = 0.2, seed: int = 42
) -> tuple[list[dict], list[dict], int]:
    """6자리 HS코드 기준 stratified split. 같은 원본에서 나온 레코드(원본 +
    그 패러프레이징들)는 _group_id로 묶어 통째로 train 또는 eval 한쪽에만 배정한다
    (그룹을 쪼개 배정하면 같은 상품을 표현만 바꾼 문장이 train/eval 양쪽에 들어가는
    데이터 누수가 생긴다). eval로 뽑힌 그룹은 원본(_is_augmented=False)만 eval에
    쓰고, 그 그룹의 패러프레이징본은 train에도 넣지 않고 버린다 — train에 넣으면
    eval 원본과 near-duplicate라 다시 새기 때문이다.
    (train, eval, 스킵된 클래스 수) 반환."""
    rng = random.Random(seed)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_class[rec["output"]["hs_code"]].append(rec)

    train, eval_ = [], []
    skipped_classes = 0
    for code, class_records in by_class.items():
        groups: dict[int, list[dict]] = defaultdict(list)
        for rec in class_records:
            groups[rec["_group_id"]].append(rec)
        group_ids = list(groups.keys())

        if len(group_ids) == 1:
            train.extend(class_records)
            skipped_classes += 1
            continue

        rng.shuffle(group_ids)
        n_eval_groups = max(1, round(len(group_ids) * eval_ratio))
        eval_group_ids = set(group_ids[:n_eval_groups])

        for gid, group_records in groups.items():
            if gid in eval_group_ids:
                originals = [r for r in group_records if not r["_is_augmented"]]
                eval_.extend(originals)  # 패러프레이징본은 버림 (train과의 근접중복 방지)
            else:
                train.extend(group_records)

    rng.shuffle(train)
    rng.shuffle(eval_)
    return train, eval_, skipped_classes


def strip_internal_fields(records: list[dict]) -> list[dict]:
    return [
        {k: v for k, v in rec.items() if k not in ("_is_augmented", "_group_id")}
        for rec in records
    ]


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def split_held_out_chapters(
    records: list[dict], exclude_chapters: set[str]
) -> tuple[list[dict], list[dict]]:
    """2자리 류(chapter) 기준으로 exclude_chapters에 속하는 레코드를 완전히 분리해낸다.
    leave-one-chapter-out 일반화 테스트용 - held_out은 train/eval split 대상에서
    아예 빠지고, 그 류를 전혀 학습하지 않은 모델을 "본 적 없는 카테고리"로
    평가하는 데만 쓴다. (included, held_out) 반환."""
    included, held_out = [], []
    for rec in records:
        chapter = rec["output"]["hs_code"][:2]
        (held_out if chapter in exclude_chapters else included).append(rec)
    return included, held_out


def run(
    input_path: Path,
    output_dir: Path,
    eval_ratio: float = 0.2,
    seed: int = 42,
    code_length: int = DEFAULT_CODE_LENGTH,
    simple_target: bool = False,
    exclude_chapters: set[str] | None = None,
) -> None:
    if not input_path.is_file():
        sys.exit(f"증강 데이터 파일을 찾을 수 없음: {input_path}")
    # eval_ratio가 0 이하면 eval이 비고, 1 이상이면 train이 비므로 로드 전에 막는다.
    if not 0 < eval_ratio < 1:
        sys.exit(f"--eval-ratio는 0보다 크고 1보다 작아야 함: {eval_ratio}")
    # code_length가 0 이하면 모든 hs_code가 빈 문자열로 정규화돼 전 레코드가 스킵되므로 로드 전에 막는다.
    if code_length < 1:
        sys.exit(f"--code-length는 1 이상이어야 함: {code_length}")
    # 2자리 숫자가 아닌 류 코드는 어떤 레코드와도 매치되지 않아 조용히 아무것도 제외하지 않으므로 로드 전에 막는다.
    if exclude_chapters:
        invalid = sorted(c for c in exclude_chapters if not (len(c) == 2 and c.isdigit()))
        if invalid:
            sys.exit(f"--exclude-chapters는 2자리 숫자 류 코드여야 함: {invalid}")
    if output_dir.is_file():
        sys.exit(f"--output-dir이 디렉터리가 아니라 파일임: {output_dir}")
    if output_dir.parent.is_file():
        sys.exit(f"--output-dir의 상위 경로가 디렉터리가 아니라 파일임: {output_dir.parent}")
    # --input이 출력 파일 중 하나와 같으면 split 후 저장 단계에서 원본을 덮어쓰므로 로드 전에 막는다.
    output_files = [output_dir / name for name in ("train.jsonl", "eval.jsonl", "held_out_eval.jsonl")]
    for output_file in output_files:
        if output_file.resolve() == input_path.resolve():
            sys.exit(f"--input이 출력 파일과 같아 원본 데이터를 덮어쓰게 됨: {output_file}")

    logger.info("증강 데이터 로드: %s", input_path)
    raw_records = load_augmented_records(input_path)
    logger.info("원본 레코드 수: %d", len(raw_records))

    converted, skipped = convert_records(raw_records, code_length, simple_target)
    logger.info("변환 완료: %d건 성공, %d건 스킵(description/hs_code 누락)", len(converted), skipped)

    if not converted:
        sys.exit("변환된 레코드가 없습니다. augmented.jsonl 형식을 확인하세요.")

    held_out: list[dict] = []
    if exclude_chapters:
        converted, held_out = split_held_out_chapters(converted, exclude_chapters)
        logger.info(
            "leave-one-chapter-out: %s류 %d건을 train/eval split 대상에서 제외하고 "
            "held_out_eval.jsonl로 분리 (원본+패러프레이징 전부 포함, 모델이 학습 중 절대 못 봄)",
            ",".join(sorted(exclude_chapters)),
            len(held_out),
        )
        # 모든 레코드가 held-out으로 빠지면 train/eval이 빈 파일로 저장되므로 split 전에 막는다.
        if not converted:
            sys.exit(f"--exclude-chapters로 모든 레코드가 제외되어 train/eval 대상이 없음: {sorted(exclude_chapters)}")

    check_class_imbalance(converted)

    train, eval_, skipped_classes = stratified_split(converted, eval_ratio=eval_ratio, seed=seed)
    logger.info(
        "split 완료: train=%d건, eval=%d건, 원본 소스 1개라 split 불가했던 클래스=%d개",
        len(train),
        len(eval_),
        skipped_classes,
    )
    eval_original_ratio = (
        sum(1 for r in eval_ if not r["_is_augmented"]) / len(eval_) if eval_ else 0.0
    )
    logger.info("eval셋 중 원본 비율: %.1f%%", 100 * eval_original_ratio)

    write_jsonl(strip_internal_fields(train), output_dir / "train.jsonl")
    write_jsonl(strip_internal_fields(eval_), output_dir / "eval.jsonl")
    logger.info("저장 완료: %s, %s", output_dir / "train.jsonl", output_dir / "eval.jsonl")

    if held_out:
        write_jsonl(strip_internal_fields(held_out), output_dir / "held_out_eval.jsonl")
        logger.info("저장 완료: %s (%d건)", output_dir / "held_out_eval.jsonl", len(held_out))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("data/processed/augmented.jsonl"), help="augmented jsonl 경로"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/processed"), help="출력 디렉토리"
    )
    parser.add_argument("--eval-ratio", type=float, default=0.2, help="eval 비율 (기본 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="셔플 시드")
    parser.add_argument(
        "--code-length",
        type=int,
        default=DEFAULT_CODE_LENGTH,
        help="split/instruction 문구 기준이 되는 HS코드 자릿수 (기본 6, 예: 4=호 단위)",
    )
    parser.add_argument(
        "--simple-target",
        action="store_true",
        help="confidence_basis 없이 hs_code만 예측하도록 completion을 단순화 (진단용)",
    )
    parser.add_argument(
        "--exclude-chapters",
        type=str,
        default=None,
        help="2자리 류 코드를 쉼표로 나열 (예: 85). 해당 류를 train/eval에서 완전히 빼고 "
        "held_out_eval.jsonl로 따로 저장 - leave-one-chapter-out 일반화 테스트용",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    exclude_chapters = (
        {c.strip() for c in args.exclude_chapters.split(",") if c.strip()}
        if args.exclude_chapters
        else None
    )
    run(
        args.input,
        args.output_dir,
        args.eval_ratio,
        args.seed,
        args.code_length,
        args.simple_target,
        exclude_chapters,
    )
