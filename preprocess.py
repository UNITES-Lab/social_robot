import pandas as pd
import cv2
from moviepy.editor import VideoFileClip
import os, sys
import re
from datetime import datetime, timedelta
import webvtt


def parse_time_to_seconds(time_str):
    """Convert time string (MM:SS or HH:MM:SS) to seconds"""
    parts = time_str.split(':')
    if len(parts) == 2:  # MM:SS format
        minutes, seconds = map(int, parts)
        return minutes * 60 + seconds
    elif len(parts) == 3:  # HH:MM:SS format - only take first two parts as MM:SS
        minutes, seconds = map(int, parts[:2])  # Only use first two parts
        return minutes * 60 + seconds
    else:
        raise ValueError(f"Invalid time format: {time_str}")

def parse_custom_duration_to_timedelta(time_str: str) -> timedelta:
    total_minutes = 0
    seconds_in_time_part = 0

    day_pattern = r"(\d+)\s+days?\s+"
    day_match = re.search(day_pattern, time_str)

    if day_match:
        days_value = int(day_match.group(1))
        total_minutes += days_value * 24
        time_part_str = time_str[day_match.end():]
    else:
        day_pattern = r"(\d+)\s+day(s)?,\s*"
        day_match = re.search(day_pattern, time_str)
        if day_match:
            days_value = int(day_match.group(1))
            total_minutes += days_value * 24
            time_part_str = time_str[day_match.end():]
        else:
            time_part_str = time_str

    time_components = time_part_str.split(':')
    if len(time_components) >= 2: 
        total_minutes += int(time_components[0]) 
        seconds_in_time_part += int(time_components[1]) 
        
    else:
        raise ValueError(f"error parsing '{time_part_str}'")

    final_total_seconds = (total_minutes * 60) + seconds_in_time_part
    return timedelta(seconds=final_total_seconds)

def parse_interval_to_seconds(interval_value):
    """Convert interval (timedelta, string, or datetime.time) to seconds"""
    if pd.isna(interval_value) or interval_value == '':
        return 0
    
    if isinstance(interval_value, pd.Timedelta):
        day_pattern = r"(\d+)\s+day(s)?\s*"
        time_str = str(interval_value)
        day_match = re.search(day_pattern, time_str)
        # import pdb;pdb.set_trace()
        if day_match:
            time_str = time_str[day_match.end():]
        parts = time_str.split(':')
        minutes, seconds = map(int, parts[:2])
        return minutes * 60 + seconds
    
    else:
        minutes = interval_value.hour
        seconds = interval_value.minute
        return minutes * 60 + seconds
    


def cut_video_segment(video_path, start_time, end_time, output_path):
    """Cut video segment from start_time to end_time (in seconds)"""
    from moviepy.editor import VideoFileClip
    
    with VideoFileClip(video_path) as video:
        # Ensure we don't exceed video duration
        start_time = max(0, start_time)
        end_time = min(video.duration, end_time)
        
        if start_time >= end_time:
            print(f"Warning: Invalid time range {start_time}-{end_time}, skipping segment")
            return False
        
        segment = video.subclip(start_time, end_time)
        segment.write_videofile(output_path, codec='libx264', audio_codec='aac')
        segment.close()


def vtt_time_to_seconds(time_str):
        """Converts a VTT timestamp string into total seconds as a float."""
        parts = time_str.split(':')
        
        h, m = 0, 0
        
        if len(parts) == 3:  # Format is HH:MM:SS.mmm
            h = int(parts[0])
            m = int(parts[1])
            s_and_ms_part = parts[2]
        elif len(parts) == 2:  # Format is MM:SS.mmm
            m = int(parts[0])
            s_and_ms_part = parts[1]
        elif len(parts) == 1:
            s_and_ms_part = parts[0]
        else:
            raise ValueError(f"Invalid VTT time string format: '{time_str}'")

        if '.' in s_and_ms_part:
            s_str, ms_str = s_and_ms_part.split('.', 1)
            s = int(s_str)
            ms = float(f"0.{ms_str.ljust(3, '0')[:3]}")
        else:
            s = int(s_and_ms_part)
            ms = 0.0
            
        return float(h * 3600 + m * 60 + s + ms)

def preprocess_transcript_anonymization(vtt_path, facilitator_name=None):
    """
    Preprocess entire transcript to anonymize speakers once
    
    Args:
        vtt_path (str): Path to input VTT file
        facilitator_name (str, optional): Name of the facilitator to identify
        
    Returns:
        tuple: (processed_captions_list, speaker_mapping_dict)
    """
    
    try:
        vtt = webvtt.read(vtt_path)
        
        # First pass: identify all unique speakers
        speakers = set()
        speaker_pattern = r'^([^:]+):\s*'
        
        for caption in vtt:
            match = re.match(speaker_pattern, caption.text.strip())
            if match:
                speaker_name = match.group(1).strip()
                speakers.add(speaker_name)
        
        # Create speaker mapping
        speaker_mapping = {}
        participant_counter = 1
        
        for speaker in sorted(speakers):  # Sort for consistent ordering
            if facilitator_name and facilitator_name.lower() in speaker.lower():
                speaker_mapping[speaker] = "Facilitator"
            else:
                speaker_mapping[speaker] = f"Participant {participant_counter}"
                participant_counter += 1
        
        print(f"Speaker mapping created: {speaker_mapping}")
        
        for caption in vtt:
            anonymized_text = caption.text
            match = re.match(speaker_pattern, caption.text.strip())
            if match:
                original_speaker = match.group(1).strip()
                if original_speaker in speaker_mapping:
                    anonymized_speaker = speaker_mapping[original_speaker]
                    anonymized_text = re.sub(
                        re.escape(original_speaker) + r':\s*', 
                        f"{anonymized_speaker}: ", 
                        caption.text, 
                        count=1
                    )
            
            caption.text = anonymized_text
        
        return vtt, speaker_mapping
        
    except Exception as e:
        raise Exception(f"Error preprocessing transcript: {str(e)}")
    
def extract_transcription_segment(vtt, start_time, end_time, output_path):
   
    segment_captions = []
    
    for caption in vtt:
        caption_start = vtt_time_to_seconds(caption.start)
        caption_end = vtt_time_to_seconds(caption.end)
        
        if caption_start < end_time and caption_end > start_time:
            segment_captions.append(caption.text)
    
    with open(output_path, 'w') as fout:
        fout.write("\n".join(segment_captions))

def create_negative_samples(start_seconds, end_seconds, facilitator, group, session, video_path, vtt, segment_name,
                            last_min_positive=False):
    """Create 1-minute negative samples between start and end time, excluding first and last minute"""
    
    effective_start = start_seconds 
    if last_min_positive:
        effective_end = end_seconds - 60  
    else:
        effective_end = end_seconds
    
    if effective_end <= effective_start:
        print(f"  Skipping {segment_name}: effective time range too small")
        return
    
    current_time = effective_start
    sample_count = 0
    
    while current_time + 60 <= effective_end:
        sample_start = current_time
        sample_end = current_time + 60
        
        start_td = timedelta(seconds=sample_start)
        end_td = timedelta(seconds=sample_end)
        
        filename_base = f"{facilitator}_G{int(group)}_S{int(session)}_{start_td}_{end_td}_NEGATIVE_{segment_name}_{sample_count+1}"
        video_output = f"videos/{filename_base}.mp4"
        vtt_output = f"transcripts_anonymized/{filename_base}.vtt"
        
        print(f"  Creating negative sample {sample_count+1}: {sample_start}s to {sample_end}s")
        
        cut_video_segment(video_path, sample_start, sample_end, video_output)
        extract_transcription_segment(vtt, sample_start, sample_end, vtt_output)
        
        current_time += 60  
        sample_count += 1
    
    print(f"  Created {sample_count} negative samples for {segment_name}")

xlsx_path = sys.argv[1]
sname = sys.argv[2]
video_path = sys.argv[3]
vtt_path = sys.argv[4]
anonymous = False if len(sys.argv) < 6 else sys.argv[5]

df = pd.read_excel(xlsx_path,sheet_name=sname)

times = []
intervals = []

for idx, row in df.iterrows():
    try:
        # Parse intervention time
        times.append(parse_custom_duration_to_timedelta(str(row['Time'])))
        # Parse interval
        intervals.append(parse_interval_to_seconds(row['Interval']))
    except:
        continue
    
row = df.iloc[0]
facilitator = row.get('Facilitator', 'Unknown')
group = row.get('Group', '0') 
# group = '0' # for pilot videos
session = row.get('Session', 'Unknown')

if not anonymous:
    vtt, speaker_mapping = preprocess_transcript_anonymization(vtt_path, facilitator_name=facilitator)
else:
    vtt = webvtt.read(vtt_path)

print("Processing positive samples (interventions)...")

for i in range(1, len(times)):
    original_start_time = times[i-1]
    original_end_time = times[i]
    interval_seconds = intervals[i] if i < len(intervals) else 0
    
    if interval_seconds > 300: 
        positive_start_time = original_end_time.total_seconds() - 60
        positive_end_time = original_end_time.total_seconds()
        
        positive_start_td = timedelta(seconds=positive_start_time)
        positive_end_td = original_end_time
        
        filename_base = f"{facilitator}_G{int(group)}_S{int(session)}_{positive_start_td}_{positive_end_td}_POSITIVE_last1min"
        
        print(f"Creating positive sample (last 1min of long segment): {filename_base}")
    else:
        positive_start_time = original_start_time.total_seconds()
        positive_end_time = original_end_time.total_seconds()
        
        filename_base = f"{facilitator}_G{int(group)}_S{int(session)}_{original_start_time}_{original_end_time}_POSITIVE_full"
        
        print(f"Creating positive sample (full segment): {filename_base}")
    
    video_output = f"videos/{filename_base}.mp4"
    vtt_output = f"transcripts_anonymized/{filename_base}.vtt"
    
    cut_video_segment(video_path, positive_start_time, positive_end_time, video_output)
    extract_transcription_segment(vtt, positive_start_time, positive_end_time, vtt_output)

print("Processing negative samples (non-interventions)...")
if intervals[0] != 0:
    if intervals[0] > 300:
        print(f"Creating negative samples before first intervention (0 to {intervals[0]}s)")
        create_negative_samples(0, intervals[0], facilitator, group, session, 
                                video_path, vtt, "before_first", last_min_positive=True)
        
        positive_start_td = times[0].total_seconds() - 60
        positive_end_td = times[0].total_seconds()
        filename = f"{facilitator}_G{int(group)}_S{int(session)}_{positive_start_td}_{positive_end_td}_POSITIVE_last1min"  
    else:
        positive_start_td = 0
        positive_end_td = times[0].total_seconds()
        filename = f"{facilitator}_G{int(group)}_S{int(session)}_{positive_start_td}_{positive_end_td}_POSITIVE"
    video_output = f"videos/{filename}.mp4"
    vtt_output = f"transcripts_anonymized/{filename}.vtt"
    cut_video_segment(video_path, positive_start_td, positive_end_td, video_output)
    extract_transcription_segment(vtt, positive_start_td, positive_end_td, vtt_output)

for i in range(1, len(times)):
    interval_seconds = intervals[i]
    # print(interval_seconds)
    if interval_seconds > 300:  # interval > 5m
        start_time = times[i - 1].total_seconds()
        end_time = times[i].total_seconds()
        
        print(f"Creating negative samples between interventions {i+1} and {i+2} "
                f"({start_time}s to {end_time}s, interval: {interval_seconds}s)")
        
        create_negative_samples(start_time, end_time, facilitator, group, session, 
                                video_path, vtt, f"between_{i+1}_{i+2}", last_min_positive=True)
        
with VideoFileClip(video_path) as video:
    video_duration = video.duration
    
if len(times) > 0:
    last_intervention_time = times[-1].total_seconds()
    remaining_time = video_duration - last_intervention_time
    
    print(f"Video duration: {video_duration}s, Last intervention: {last_intervention_time}s, "
            f"Remaining time: {remaining_time}s")
    
    if remaining_time > 60: 
        print(f"Creating negative samples after last intervention "
                f"({last_intervention_time}s to {video_duration}s)")
        
        create_negative_samples(last_intervention_time, video_duration, facilitator, group, session, 
                                video_path, vtt, "after_last")
    else:
        print(f"Remaining time after last intervention ({remaining_time:.1f}s) is less than 1 minute, skipping")
