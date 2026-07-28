"""Merge word intervals into speech units and annotate silent pauses.

Pipeline position: step 3, run on the TextGrids produced by
`audio_processor_detect_speaker.py` (updates them in place).

For each speech tier ("clue-giver" / "guesser"), adjacent word intervals
separated by less than 200 ms are merged into a single interval (texts
concatenated); gaps of 200 ms or more are filled with an explicit `<pause>`
interval. Background tiers such as "noise" are preserved as-is — no pauses are
inserted there — and any speech-like content that ended up on a background
tier is first relocated to the closest-in-time speech tier
(`correct_tier_assignments`).

Expected layout: `Input/<pair_id>/all_textgrids/*.TextGrid` (in-place update).
"""

import os
import re
from pathlib import Path

def parse_textgrid(textgrid_path):
    """Parse a TextGrid file and extract tiers with intervals."""
    with open(textgrid_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Parse global xmin and xmax first
    global_xmin = None
    global_xmax = None
    
    tiers = []
    current_tier = None
    current_interval = None
    
    for line in lines:
        line = line.strip()
        
        # Parse global boundaries
        if line.startswith('xmin = ') and global_xmin is None:
            global_xmin = float(line.split('= ')[1])
        elif line.startswith('xmax = ') and global_xmax is None:
            global_xmax = float(line.split('= ')[1])
        
        # Parse tier header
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
        
        # Parse intervals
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
    
    # Add last interval and tier
    if current_interval and 'xmin' in current_interval:
        if 'text' not in current_interval:
            current_interval['text'] = ""
        current_tier['intervals'].append(current_interval)
    if current_tier and current_tier.get('name'):
        tiers.append(current_tier)
    
    # Use global boundaries or calculate from tiers
    xmin = global_xmin if global_xmin is not None else (min(tier['xmin'] for tier in tiers) if tiers else 0.0)
    xmax = global_xmax if global_xmax is not None else (max(tier['xmax'] for tier in tiers) if tiers else 1.0)
    
    return {'xmin': xmin, 'xmax': xmax, 'tiers': tiers}

def is_speech_content(text):
    """Determine if text content represents speech."""
    if not text or not text.strip():
        return False

    text = text.strip()

    # Check for obvious speech patterns
    speech_indicators = [
        lambda t: t.endswith('?'),  # Questions
        lambda t: t.endswith('.'),  # Statements
        lambda t: t.endswith('!'),  # Exclamations
        lambda t: len(t.split()) > 1,  # Multi-word phrases
        lambda t: any(word.lower() in ['yes', 'no', 'okay', 'um', 'uh', 'hmm'] for word in t.split()),  # Common speech words
    ]

    return any(indicator(text) for indicator in speech_indicators)

def correct_tier_assignments(data):
    """Move misplaced speech content from background tiers to appropriate speech tiers."""
    speech_tiers = []
    background_tiers = []

    # Classify tiers
    for tier in data['tiers']:
        tier_type = classify_tier_type(tier['name'])
        if tier_type == 'speech':
            speech_tiers.append(tier)
        else:
            background_tiers.append(tier)

    # Find misplaced speech content in background tiers
    for bg_tier in background_tiers:
        intervals_to_remove = []
        intervals_to_relocate = []

        for i, interval in enumerate(bg_tier['intervals']):
            if is_speech_content(interval.get('text', '')):
                intervals_to_remove.append(i)
                intervals_to_relocate.append(interval)

        # Remove from background tier (in reverse order to maintain indices)
        for i in reversed(intervals_to_remove):
            bg_tier['intervals'].pop(i)

        # Find best speech tier to place the content
        for interval in intervals_to_relocate:
            best_tier = find_best_speech_tier(interval, speech_tiers)
            if best_tier:
                best_tier['intervals'].append(interval)

def find_best_speech_tier(interval, speech_tiers):
    """Find the best speech tier for a misplaced interval based on timing and existing content."""
    interval_time = (interval['xmin'] + interval['xmax']) / 2

    # Find tier with closest timing
    best_tier = None
    min_distance = float('inf')

    for tier in speech_tiers:
        if not tier['intervals']:
            # Empty tier - could be a good candidate
            if best_tier is None:
                best_tier = tier
            continue

        # Find closest interval in this tier
        for tier_interval in tier['intervals']:
            tier_time = (tier_interval['xmin'] + tier_interval['xmax']) / 2
            distance = abs(tier_time - interval_time)

            if distance < min_distance:
                min_distance = distance
                best_tier = tier

    return best_tier or (speech_tiers[0] if speech_tiers else None)

def classify_tier_type(tier_name):
    """Classify tier type based on name patterns."""
    tier_name_lower = tier_name.lower()

    # Speech/participant tiers that should have pauses added
    speech_patterns = ['clue-giver', 'guesser', 'speaker', 'participant', 'talker']

    # Background/annotation tiers that should be preserved as-is
    background_patterns = ['noise', 'background', 'environment', 'music', 'sound']

    for pattern in speech_patterns:
        if pattern in tier_name_lower:
            return 'speech'

    for pattern in background_patterns:
        if pattern in tier_name_lower:
            return 'background'

    # Default to speech if uncertain
    return 'speech'

def process_tier_intervals(intervals, threshold_ms=200, tier_xmin=0.0, tier_xmax=1.0, tier_type='speech'):
    """Process intervals: merge close ones and add pauses for large gaps."""
    if not intervals:
        return []

    threshold = threshold_ms / 1000.0  # Convert to seconds
    processed = []

    # Sort intervals by start time
    sorted_intervals = sorted(intervals, key=lambda x: x['xmin'])

    # Filter out empty intervals
    non_empty_intervals = [interval for interval in sorted_intervals if interval.get('text', '').strip()]

    if not non_empty_intervals:
        # If no non-empty intervals, return original intervals for background tiers
        # or empty list for speech tiers
        return sorted_intervals if tier_type == 'background' else []

    current = non_empty_intervals[0].copy()

    for next_interval in non_empty_intervals[1:]:
        gap = next_interval['xmin'] - current['xmax']

        if gap < threshold:
            # Merge intervals: extend current to include next
            current['xmax'] = next_interval['xmax']
            if current['text'] and next_interval['text']:
                current['text'] = current['text'] + ' ' + next_interval['text']
            elif next_interval['text']:
                current['text'] = next_interval['text']
        else:
            # Add current interval
            processed.append(current)

            # Add pause only for speech tiers and if gap is significant
            if tier_type == 'speech' and gap >= threshold:
                pause = {
                    'xmin': current['xmax'],
                    'xmax': next_interval['xmin'],
                    'text': '<pause>'
                }
                processed.append(pause)

            # Start new current interval
            current = next_interval.copy()

    # Add the last interval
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
    """Process a single TextGrid file and create enhanced version."""
    try:
        # Parse original TextGrid
        data = parse_textgrid(textgrid_path)
        
        # Correct misplaced speech content before processing
        correct_tier_assignments(data)

        # Process each tier with appropriate strategy
        for tier in data['tiers']:
            tier_type = classify_tier_type(tier['name'])
            tier['intervals'] = process_tier_intervals(
                tier['intervals'],
                tier_xmin=tier['xmin'],
                tier_xmax=tier['xmax'],
                tier_type=tier_type
            )
        
        # Replace original file
        input_path = Path(textgrid_path)

        # Write new TextGrid content to original file
        content = create_textgrid_content(data)
        with open(textgrid_path, 'w', encoding='utf-8') as f:
            f.write(content)

        print(f"  Updated {input_path.name}")
        return True
        
    except Exception as e:
        print(f"  Error processing {textgrid_path}: {e}")
        return False

def main():
    """Main function to process all TextGrid files in all_textgrids folders."""
    input_dir = Path("Input")

    if not input_dir.exists():
        print(f"Input directory '{input_dir}' not found")
        return

    total_processed = 0
    total_success = 0

    # Loop through session folders (e.g., 101_201, 102_202)
    for session_folder in input_dir.iterdir():
        if not session_folder.is_dir():
            continue

        print(f"\nProcessing session: {session_folder.name}")

        # Look for all_textgrids folder
        textgrids_folder = session_folder / "all_textgrids"

        if not textgrids_folder.exists():
            print(f"  No 'all_textgrids' folder found in {session_folder.name}")
            continue

        print(f"  Processing all_textgrids folder...")

        # Find TextGrid files
        textgrid_files = list(textgrids_folder.glob("*.TextGrid"))

        if not textgrid_files:
            print(f"    No TextGrid files found in {textgrids_folder.name}")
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