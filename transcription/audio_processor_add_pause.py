import os
import re
from pathlib import Path


def parse_textgrid(textgrid_path):
    """Parse a TextGrid file and extract tiers with intervals."""
    with open(textgrid_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    global_xmin = None
    global_xmax = None

    tiers = []
    current_tier = None
    current_interval = None

    for line in lines:
        line = line.strip()

        if line.startswith('xmin = ') and global_xmin is None:
            global_xmin = float(line.split('= ')[1])
        elif line.startswith('xmax = ') and global_xmax is None:
            global_xmax = float(line.split('= ')[1])

        elif line.startswith('item [') and ']:' in line:
            if current_tier and current_tier.get('name'):
                tiers.append(current_tier)
            current_tier = {'intervals': []}
        elif line.startswith('name = "') and current_tier is not None:
            current_tier['name'] = line.split('"')[1]
        elif line.startswith('xmin = ') and 'intervals' not in line and current_tier is not None and 'xmin' not in current_tier:
            current_tier['xmin'] = float(line.split('= ')[1])
        elif line.startswith('xmax = ') and 'intervals' not in line and current_tier is not None and 'xmax' not in current_tier:
            current_tier['xmax'] = float(line.split('= ')[1])

        elif line.startswith('intervals [') and ']:' in line:
            if current_interval and 'xmin' in current_interval:
                if 'text' not in current_interval:
                    current_interval['text'] = ""
                current_tier['intervals'].append(current_interval)
            current_interval = {}
        elif line.startswith('xmin = ') and current_interval is not None:
            current_interval['xmin'] = float(line.split('= ')[1])
        elif line.startswith('xmax = ') and current_interval is not None:
            current_interval['xmax'] = float(line.split('= ')[1])
        elif line.startswith('text = "') and current_interval is not None:
            current_interval['text'] = line.split('"')[1]

    if current_interval and 'xmin' in current_interval:
        if 'text' not in current_interval:
            current_interval['text'] = ""
        current_tier['intervals'].append(current_interval)
    if current_tier and current_tier.get('name'):
        tiers.append(current_tier)

    xmin = global_xmin if global_xmin is not None else (min(tier['xmin'] for tier in tiers) if tiers else 0.0)
    xmax = global_xmax if global_xmax is not None else (max(tier['xmax'] for tier in tiers) if tiers else 1.0)

    return {'xmin': xmin, 'xmax': xmax, 'tiers': tiers}


def process_tier_intervals(intervals, threshold_ms=150):
    """Process intervals: merge close ones and add <pause> markers for gaps."""
    if not intervals:
        return []

    threshold = threshold_ms / 1000.0

    processed = []
    sorted_intervals = sorted(intervals, key=lambda x: x['xmin'])
    current = sorted_intervals[0].copy()

    for next_interval in sorted_intervals[1:]:
        gap = next_interval['xmin'] - current['xmax']

        if gap < threshold:
            # Merge intervals: extend current to include next
            current['xmax'] = next_interval['xmax']
            if current['text'] and next_interval['text']:
                current['text'] = current['text'] + ' ' + next_interval['text']
            elif next_interval['text']:
                current['text'] = next_interval['text']
        else:
            processed.append(current)

            # Add pause marker for gaps >= threshold
            if gap >= threshold:
                pause = {
                    'xmin': current['xmax'],
                    'xmax': next_interval['xmin'],
                    'text': '<pause>'
                }
                processed.append(pause)

            current = next_interval.copy()

    processed.append(current)
    return processed


def create_textgrid_content(data):
    """Create TextGrid file content from parsed data."""
    content = f'''File type = "ooTextFile"
Object class = "TextGrid"

xmin = {data['xmin']}
xmax = {data['xmax']}
tiers? <exists>
size = {len(data['tiers'])}
item []:
'''

    for tier_idx, tier in enumerate(data['tiers'], 1):
        intervals = tier['intervals']
        content += f'''    item [{tier_idx}]:
        class = "IntervalTier"
        name = "{tier['name']}"
        xmin = {tier['xmin']}
        xmax = {tier['xmax']}
        intervals: size = {len(intervals)}
'''

        for int_idx, interval in enumerate(intervals, 1):
            content += f'''        intervals [{int_idx}]:
            xmin = {interval['xmin']}
            xmax = {interval['xmax']}
            text = "{interval['text']}"
'''

    return content


def process_textgrid_file(textgrid_path):
    """Process a single TextGrid file and create enhanced version with pauses."""
    try:
        data = parse_textgrid(textgrid_path)

        for tier in data['tiers']:
            tier['intervals'] = process_tier_intervals(tier['intervals'])

        input_path = Path(textgrid_path)
        output_path = input_path.parent / f"{input_path.stem}_with_pauses.TextGrid"

        content = create_textgrid_content(data)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)

        print(f"  Created {output_path.name}")
        return True

    except Exception as e:
        print(f"  Error processing {textgrid_path}: {e}")
        return False


def main():
    """Main function to process all TextGrid files in Trial folders."""
    input_dir = Path("Input")

    if not input_dir.exists():
        print(f"Input directory '{input_dir}' not found")
        return

    total_processed = 0
    total_success = 0

    for session_folder in input_dir.iterdir():
        if not session_folder.is_dir():
            continue

        print(f"\nProcessing session: {session_folder.name}")

        trial_folders = [f for f in session_folder.iterdir()
                         if f.is_dir() and f.name.startswith("Trial_")]

        if not trial_folders:
            print(f"  No Trial_* folders found in {session_folder.name}")
            continue

        for trial_folder in trial_folders:
            print(f"  Processing {trial_folder.name}...")

            textgrid_files = list(trial_folder.glob("*.TextGrid"))

            if not textgrid_files:
                print(f"    No TextGrid files found in {trial_folder.name}")
                continue

            for textgrid_file in textgrid_files:
                total_processed += 1
                if process_textgrid_file(textgrid_file):
                    total_success += 1

    print(f"\n=== Summary ===")
    print(f"Total TextGrid files processed: {total_processed}")
    print(f"Successful: {total_success}")
    print(f"Failed: {total_processed - total_success}")


if __name__ == "__main__":
    main()
