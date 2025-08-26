# Add these imports at the top of your existing file
import pickle
import numpy as np
import os
import re
import csv
import json
from datetime import datetime, timedelta
from azure.ai.inference import ChatCompletionsClient
from azure.core.credentials import AzureKeyCredential
import webvtt
import docx2txt
from typing import Dict, List, Tuple, Optional
import time
import random
from typing import Dict, Any
from pathlib import Path

os.environ["AZURE_INFERENCE_CREDENTIAL"] = ""  # Set your API key here
API_KEY = os.getenv("AZURE_INFERENCE_CREDENTIAL", '')
ENDPOINT = ''  # Your endpoint
MODEL_NAME = "gpt-4"  # Your deployed model name

class MeetingInterventionAgent:
    def __init__(self, api_key: str, endpoint: str, model_name: str = "gpt-4"):
        """Initialize the intervention agent with Azure OpenAI credentials"""
        self.client = ChatCompletionsClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(api_key)
        )
        self.model_name = model_name
        self.session_context = {} 
        self.intervention_log = [] 
        
        
        with open('saved_models/best_classifier.pkl', 'rb') as f:
            self.classifier = pickle.load(f)
        with open('saved_models/scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)
        
        self.encoding_features = {
            ## Member's action part
            # Attendance and participation features (numeric)
            "member_late_numeric": "How many members connect after the session has started? Provide numeric answer (e.g., 0, 1, 2).",
            "member_camera_off_numeric": "How many members join with audio only? Provide numeric answer (e.g., 0, 1, 2).",
            "member_camera_ceiling_floor": "How many participants focus camera on ceiling/floor instead of face? Provide numeric answer (e.g., 0, 1, 2).",
            "member_dark_numeric": "How many members join from a dark room? Provide numeric answer (e.g., 0, 1, 2).",
            "member_privacy_issue": "How many members have other adults in their space? Provide numeric answer (e.g., 0, 1, 2).",

            # Members absence and missed sessions (2 yes/no, 1 scale question)
            "member_absence_question": "Does facilitator ask member who missed prior session to explain why they were absent? Answer Yes/No.",
            "member_missed_session_question": "Scale 1-5: How much do group members who missed one session ask what happened during that session?",
            "member_missed_session_answer": "Does facilitator ask group members if they want to brief the absent member about previous session? Answer Yes/No.",
            
            # Substance use (numeric)
            "member_cigarette_numeric": "How many members light cigarettes during session? Provide numeric answer (e.g., 0, 1, 2).",
            "member_drinks_numeric": "How many members drink alcoholic beverages during session? Provide numeric answer (e.g., 0, 1, 2).",
            
            # Behavioral issues (1-5 scale, numeric)
            "member_denies_changes": "Scale 1-5: When facilitator asks about changes, how much does the member deny wanting changes?",
            "member_lecturer_behavior": "Scale 1-5: How much does the member try to lecture or teach others?",
            "member_monopolize": "Scale 1-5: How much does the member monopolize conversation?",
            "member_unfocused": "Scale 1-5: How much does the member speak without getting to the point?",
            "member_arrogant": "Scale 1-5: How much does the member talk condescendingly or criticize others?",
            "member_disengaged": "Scale 1-5: How much does the member need encouragement to participate?",
            "member_distressed": "Scale 1-5: How much does the member cry or show distress?",
            "member_angry": "Scale 1-5: How much does the member appear angry?",
            "member_afraid": "Scale 1-5: How much is the member afraid to undertake changes?",
            "member_minimizes": "Scale 1-5: How much does the member minimize emotional issues when discussing them?",
            "member_passive": "How many members remain passive during session? Provide numeric answer (e.g., 0, 1, 2).",
            "member_self_harm": "How many members report self-harm or exhibit signs of it? Provide numeric answer (e.g., 0, 1, 2).",
        }
        
        self.session_procedures = {
            1: {
                "stage_focus": "Community building and initial goal formation",
                "expected_behaviors": [
                    "Facilitator explaining intervention goals (community creation, mutual support, reducing judgment)",
                    "Self-introductions with personal background and expectations",
                    "Participants sharing social connection goals or relationship concerns", 
                    "Setting specific, achievable short-term goals",
                    "Encouraging HIV/HCV testing and GROV platform use"
                ],
                "key_interactions": "Look for introductory exchanges, goal-setting discussions, and community-building activities"
            },
            2: {
                "stage_focus": "Health-focused goal review and medical care planning", 
                "expected_behaviors": [
                    "Reviewing progress on previously set goals",
                    "Discussing health status and medical care frequency",
                    "Addressing medical fears and treatment barriers",
                    "Setting health-related goals (testing, insurance, healthcare access)",
                    "Planning specific medical actions with timeline and location"
                ],
                "key_interactions": "Look for goal progress reports, health discussions, and medical care planning"
            },
            3: {
                "stage_focus": "Long-term planning and session closure",
                "expected_behaviors": [
                    "Final review of weekly goals and progress",
                    "Setting 3-6 month longer-term objectives", 
                    "Reflecting on group experience and personal growth",
                    "Expressing appreciation and farewell sentiments",
                    "Commitment to continued engagement and survey completion"
                ],
                "key_interactions": "Look for future planning discussions, group reflections, and closure activities"
            }
        }

    def predict_intervention(self, processed_features):
        
        try:
            feature_vector = []
            for feature_name in self.encoding_features.keys():
                value = processed_features.get(feature_name, 0)
                if value is None or value == "ERROR":
                    value = 0
                feature_vector.append(float(value))
            
            feature_vector = np.array(feature_vector).reshape(1, -1)
            feature_vector_scaled = self.scaler.transform(feature_vector)
            
            prediction = self.classifier.predict(feature_vector_scaled)[0]
            probability = self.classifier.predict_proba(feature_vector_scaled)[0, 1]
            
            return bool(prediction), float(probability)
        except:
            return None  # Fall back to LLM

     
# save functions
def save_results_to_csv(agent, results: List[Dict], output_file: str):
    """Save analysis results to CSV file"""
    
    if not results:
        print("No results to save")
        return
    
    headers = [
        'Filename', 'Facilitator', 'Group', 'Session', 'TimeSegment', 
        'StartTime', 'EndTime', 'Label', 'TranscriptLength', 
        'InterventionNeeded', 'UrgencyLevel', 'InterventionType', 'RecommendedAction'
    ]
    
    headers.extend(agent.encoding_features.keys())
    
    # Write CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        
        for result in results:
            row = [
                result['metadata']['filename'],
                result['metadata']['facilitator'],
                result['metadata']['group_number'],
                result['metadata']['session_number'],
                result['metadata']['time_segment'],
                result['metadata']['start_time'],
                result['metadata']['end_time'],
                result['metadata']['label'],
                result['transcript_length'],
            ]
            
            # Add encoded features
            for feature_key in agent.encoding_features.keys():
                row.append(result['encoded_features'].get(feature_key, ''))
            
            # Add summary and rationale
            if not encode_only:
                row.extend([
                    result['intervention_assessment']['intervention_needed'],
                    result['intervention_assessment']['recommended_action'],
                    result['intervention_assessment']['urgency_level'],
                    result['intervention_assessment']['intervention_type'],
                    result['intervention_assessment']['specific_issues'],
                    result['intervention_assessment']['rationale'],
                    result['segment_summary'],
                        ])
            
            writer.writerow(row)

def save_intervention_log(agent, log_file: str):
    """Save intervention log to JSON file"""
    with open(log_file, 'w', encoding='utf-8') as file:
        json.dump(agent.intervention_log, file, indent=2, ensure_ascii=False)

def postprocess_features(encoded_features):
    # Process numeric answers
    numeric_features = ['member_late_numeric', 'member_camera_off_numeric', 'member_camera_ceiling_floor', 
                    'member_dark_numeric', 'member_privacy_issue', 'member_cigarette_numeric', 
                    'member_drinks_numeric', 'member_passive', 'member_self_harm']

    # Process scale ratings 
    scale_features = ['member_missed_session_question', 'member_denies_changes', 'member_lecturer_behavior',
                    'member_monopolize', 'member_unfocused', 'member_arrogant', 'member_disengaged',
                    'member_distressed', 'member_angry', 'member_afraid', 'member_minimizes']

    # Process yes/no questions
    yesno_features = ['member_absence_question', 'member_missed_session_answer']

    processed_features = {}

    for key, value in encoded_features.items():
        if key in numeric_features:
            # Extract first number
            match = re.search(r'\d+', value)
            processed_features[key] = int(match.group()) if match else None
            
        elif key in scale_features:
            # Extract rating number
            match = re.search(r'Rating: (\d+)/5', value)
            processed_features[key] = int(match.group(1)) if match else None
            
        elif key in yesno_features:
            # Extract first yes/no
            match = re.search(r'^(Yes|No)', value)
            processed_features[key] = match.group(1) if match else None
    
    return processed_features

# get metadata
def parse_filename(filename: str) -> Tuple[str, int, int, str, str]:
    """Parse filename to extract group info and time segment"""
    # Pattern: Devlin_G12_S3_0:14:27_0:19:16
    pattern = r'(.+)_G(\d+)_S(\d+)_([\d:.]+)_([\d:.]+)_(POSITIVE|NEGATIVE)'
    match = re.search(pattern, filename)
    
    if match:
        facilitator = match.group(1)
        group_num = int(match.group(2))
        session_num = int(match.group(3))
        start_time = match.group(4)
        end_time = match.group(5)
        # label = bool(match.group(6))
        label = 0 if match.group(6) == 'NEGATIVE' else 1
        return facilitator, group_num, session_num, start_time, end_time, label
    else:
        raise ValueError(f"Filename {filename} does not match expected pattern")

# core functions

def get_format_form(question):
    question_lower = question.lower()
    
    # Numeric responses
    if any(phrase in question_lower for phrase in ['numeric answer', 'provide number', 'calculate', 'how many', 'what percentage']):
        return "NUMERIC FORMAT: Provide only the final numeric value with appropriate units. Show brief calculation if complex. Example: '42 meters' or '15.7%'"
    
    # Scale ratings
    elif any(phrase in question_lower for phrase in ['scale 1-5', 'rate 1-5', '1-5 scale', 'score out of 5']):
        return "SCALE FORMAT: Start with the numeric rating, then provide 1-2 sentence justification. Format: 'Rating: X/5 - [brief reason]'"
    
    # Yes/No questions
    elif any(phrase in question_lower for phrase in ['answer yes/no', 'yes or no', 'true/false', 'is it true']):
        return "YES/NO FORMAT: Start with clear 'Yes' or 'No', followed by concise explanation. Format: 'Yes/No - [brief reasoning]'"
    
    else:
        raise NotImplementedError
    
def make_request_with_retry(agent, payload: Dict[str, Any], max_retries: int = 5) -> Any:
    for attempt in range(max_retries):
        try:
            response = agent.client.complete(payload)
            return response
        except Exception as e:
            if "429" in str(e) or "rate limit" in str(e).lower():
                if attempt == max_retries - 1:
                    raise e
                
                # Extract wait time from error message or use exponential backoff
                wait_time = 2 ** attempt + random.uniform(0, 1)
                print(f"Rate limit hit. Waiting {wait_time:.2f} seconds before retry {attempt + 1}")
                time.sleep(wait_time)
            else:
                raise e
    
    raise Exception("Max retries exceeded")
    
def json_decode(json_string: str) -> Dict[str, Any]:
    try:
        json_match = re.search(r'\{.*\}', json_string, re.DOTALL)
        if json_match:
            parsed_data = json.loads(json_match.group(0))
        else:
            parsed_data = {}
        
        # Ensure all required fields with placeholders
        output = {
            "intervention_needed": parsed_data.get("intervention_needed", True),
            "urgency_level": parsed_data.get("urgency_level", "medium"),
            "intervention_type": parsed_data.get("intervention_type", "manual_review_required"),
            "specific_issues": parsed_data.get("specific_issues", ["assessment_needed"]),
            "recommended_action": parsed_data.get("recommended_action", "Professional review recommended"),
            "rationale": parsed_data.get("rationale", f"ML classifier prediction (probability: {probability:.3f})")
        }
        
    except (json.JSONDecodeError, Exception):
        # Fallback if JSON parsing fails
        output = {
            "intervention_needed": True,
            "urgency_level": "medium",
            "intervention_type": "manual_review_required",
            "specific_issues": ["parsing_failed"],
            "recommended_action": "Manual review required - parsing failed",
            "rationale": f"Failed to parse response. Original: {response_content[:100]}..."
        }
    return output

def encode_features(agent, transcript: str, session_num: int, previous_summary: str = "") -> Dict[str, str]:
    """Encode features from transcript segment"""
    
    # Build context-aware prompt
    session_info = agent.session_procedures.get(session_num, {})

    context_prompt = f"""
As a social psychology researcher analyzing group intervention sessions for drug use, 
encode the following transcript segment accurately and objectively.

SESSION CONTEXT:
- Session {session_num}
- Session Focus: {session_info['stage_focus']}
- Previous segment summary: {previous_summary}

STAGE-SPECIFIC EXPECTATIONS:
This session stage typically involves:
{chr(10).join(f"• {behavior}" for behavior in session_info['expected_behaviors'])}

ANALYSIS FOCUS:
{session_info['key_interactions']}

IMPORTANT GUIDELINES:
- Do not mention group members by name or any identifiable references
- Focus solely on behaviors and interactions described
- Consider the session stage when interpreting participant actions

TRANSCRIPT SEGMENT:'''
{transcript}
'''

Please analyze this segment and answer the question based only on what you observe in this specific time period.
"""

    responses = {}
    
    # Encode each feature
    for feature_key, question in agent.encoding_features.items():
        format_prompt = get_format_form(question)
        context_prompt += f'\n{format_prompt}'
        messages = [{"role": "system", "content": context_prompt}, {"role": "user", "content": question}]
        
        try:
            payload = {
                "messages": messages,
                "max_tokens": 4096,
                "temperature": 0.1,  # Low temperature for consistent coding
                "top_p": 1,
                "stop": []
            }
            response = make_request_with_retry(agent, payload)
    
            response_text = response.choices[0].message.content.strip()
            responses[feature_key] = response_text
            
            # Add response to context for follow-up questions
            # messages.append({"role": "assistant", "content": response_text})
            
        except Exception as e:
            print(f"Error encoding feature {feature_key}: {e}")
            responses[feature_key] = "ERROR"
    
    return responses

def generate_segment_summary(agent, transcript: str, encoded_features: Dict[str, str], 
                            session_num: int, time_segment: str, previous_summary: str = "") -> str:
    """Generate iterative summary that builds upon previous segment summaries"""
    
    session_info = agent.session_procedures.get(session_num, {})
    
    if previous_summary:
        # Iterative summary building on previous context
        summary_prompt = f"""
You are creating an iterative summary of a group intervention session by incorporating the current segment with the previous cumulative summary.

SESSION {session_num}
SESSION GOALS: {', '.join(session_info['stage_focus'])}
SESSION KEY ACTIVITIES: {', '.join(session_info['expected_behaviors'])}
CURRENT TIME SEGMENT: {time_segment}

PREVIOUS CUMULATIVE SUMMARY:
{previous_summary}

CURRENT SEGMENT TRANSCRIPT:
{transcript}

CURRENT SEGMENT ENCODED FEATURES:
{json.dumps(encoded_features, indent=2)}

Create an updated cumulative summary that:
1. Integrates key developments from the current segment with previous context
2. Shows progression of group dynamics and facilitator effectiveness over time
3. Tracks evolution of member engagement and behaviors
4. Notes cumulative progress toward session goals
5. Highlights patterns emerging across segments (improving/declining trends)
6. Identifies ongoing issues that need continued attention
7. Maintains continuity of individual member behaviors and facilitator responses

Structure your response as:

**OVERALL SESSION PROGRESS:**
[How the session is developing overall, key themes, trajectory]

**CURRENT SEGMENT HIGHLIGHTS:**
[Key events, discussions, and behaviors in this specific time period]

**CUMULATIVE DYNAMICS:**
[Patterns in group engagement, facilitator effectiveness, member behaviors over time]

**ONGOING CONCERNS & PROGRESS:**
[Issues that persist, improvements noted, goals being addressed]

Keep the summary comprehensive but focused (6-8 sentences total) to provide rich context for analyzing subsequent segments.
"""
    else:

# ENCODED FEATURES: #reduced for too long
# {json.dumps(encoded_features, indent=2)}
        # First segment summary
        summary_prompt = f"""
Create an initial summary for the first segment of this group intervention session.

SESSION {session_num}
SESSION GOALS: {', '.join(session_info['stage_focus'])}
SESSION KEY ACTIVITIES: {', '.join(session_info['expected_behaviors'])}
TIME SEGMENT: {time_segment}

SEGMENT TRANSCRIPT:'''
{transcript}
'''

Create a foundational summary that establishes:
1. Initial group composition and engagement level
2. Facilitator's opening approach and effectiveness
3. Early group dynamics and member interactions
4. Progress toward session opening goals
5. Any early concerns or positive indicators
6. Setting/tone established for the session

Structure your response as:

**SESSION OPENING:**
[How the session began, initial setup and introductions]

**INITIAL GROUP DYNAMICS:**
[Early member engagement, participation patterns, group atmosphere]

**FACILITATOR APPROACH:**
[Facilitator's initial style, interventions, rule-setting]

**EARLY INDICATORS:**
[Promising signs, potential concerns, baseline behaviors]

Keep the summary comprehensive but focused (6-8 sentences total) to establish context for subsequent segments.
"""
    
    try:
        payload = {
            "messages": [{"role": "system", "content": summary_prompt}],
            "max_tokens": 4096,
            "temperature": 0.3,
            "top_p": 1,
            "stop": []
        }
        response = agent.client.complete(payload)
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error generating summary: {e}")
        return f"Summary generation failed for {time_segment}"

def assess_intervention_need(agent, encoded_features: Dict[str, str], transcript: str, segment_summary: str, 
                            session_num: int, previous_summaries: List[str], example_transcript_path: List[str]) -> Dict[str, any]:
    """Determine if facilitator intervention is needed using ML classifier first, then LLM for recommendations"""
    
    # Get processed features
    processed_features = postprocess_features(encoded_features)
    
    # Try ML prediction first
    ml_result = agent.predict_intervention(processed_features)
    
    if ml_result is not None:
        intervention_needed, probability = ml_result
        
        if intervention_needed:
            # Use LLM to generate specific recommendation
            session_info = agent.session_procedures.get(session_num, {})
            
            recommendation_prompt = f"""
As an expert in group intervention facilitation, provide a specific recommendation for this segment 
where intervention has been flagged as needed by our analysis system.

SESSION {session_num} CONTEXT:
- Focus: {session_info.get('stage_focus', '')}  
- Expected activities: {', '.join(session_info.get('expected_behaviors', []))}

HUMAN ANNOTATION EXAMPLES:
- EXAMPLE 1:
    - Transcript: '''{Path(example_transcript_path[0]).read_text(encoding='utf-8')}'''
    - Assessment Output:
    {{
    "intervention_needed": true,
    "urgency_level": "medium",
    "intervention_type": "redirect",
    "specific_issues": [
        "no group member engagement",
        "missing peer support opportunities",
        "passive facilitation"
    ],
    "recommended_action": "Actively facilitate group interaction by asking participants to respond to each other's sharing and encourage mutual support",
    "rationale": "Facilitator is passively listening while participants share deeply personal relationship experiences but missing opportunities to engage other group members in providing feedback, support, or relating their own similar experiences"
    }}

- EXAMPLE 2:
    - Transcript: {Path(example_transcript_path[1]).read_text(encoding='utf-8')}
    - Assessment Output:
    {{
    "intervention_needed": true,
    "urgency_level": "medium",
    "intervention_type": "support",
    "specific_issues": [
        "missing outcome assessment",
        "no satisfaction check",
        "incomplete emotional impact review"
    ],
    "recommended_action": "Ask about satisfaction with communication outcomes and emotional impact",
    "rationale": "Facilitator is exploring communication barriers but should first assess how satisfied the participant feels with their progress and the emotional benefits they experienced from successfully communicating their needs"
    }}


- EXAMPLE 3:
    - Transcript: {Path(example_transcript_path[2]).read_text(encoding='utf-8')}
    - Assessment Output:
    {{
    "intervention_needed": true,
    "urgency_level": "low",
    "intervention_type": "rule-setting",
    "specific_issues": [
        "member camera off ",
        "reduced engagement quality",
    ],
    "recommended_action": "Establish camera usage expectations for full participation and group connection",
    "rationale": "Good peer support is happening between participants but facilitator hasn't addressed technical participation standards, which impacts group cohesion and engagement quality"
    }}

- EXAMPLE 4:
    - Transcript: {Path(example_transcript_path[3]).read_text(encoding='utf-8')}
    - Assessment Output:
    {{
    "intervention_needed": false,
    "urgency_level": "none",
    "intervention_type": "none",
    "specific_issues": [],
    "recommended_action": "Continue current approach - no intervention needed",
    "rationale": "This appears to be facilitator-supervisor consultation or planning discussion rather than active group session with participants, so standard intervention criteria do not apply"
    }}
    
CURRENT SEGMENT TRANSCRIPT:
'''{transcript}'''

SEGMENT ANALYSIS:
{segment_summary}

PREVIOUS CONTEXT:
{' | '.join(previous_summaries[-2:]) if previous_summaries else 'No previous context'}

Based on the transcript and context, provide a specific, actionable recommendation for what 
the facilitator should do. Be concise and practical. Note that for "intervention_type" you can recommend some from these, or other types:
- "redirect" interventions (shifting attention/focus between participants or topics)
- "support" interventions (providing encouragement, validation, or facilitating peer support)
- "rule-setting" interventions (establishing participation standards, technical requirements, or behavioral expectations)
- "goal" interventions (initiating, exploring, or tracking participant goals)
- "health" interventions (addressing medical follow-up, substance use, or resource connections).

Provide assessment in this JSON format:
{{
    "intervention_needed": true,
    "urgency_level": "medium",
    "intervention_type": "type of intervention(s)",
    "specific_issues": ["list", "of", "specific", "issues", "identified"],
    "recommended_action": "concise intervention recommendation",
    "rationale": "explanation of assessment"
}}
"""
            
        try:
            payload = {
                "messages": [{"role": "system", "content": recommendation_prompt}],
                "max_tokens": 1024,
                "temperature": 0.2,
                "top_p": 1,
                "stop": []
            }
            response = agent.client.complete(payload)
            response_content = response.choices[0].message.content.strip()
        
            return json_decode(response_content)
        
        except Exception as e:
            print(f"Error assessing intervention need: {e}")
            return {
                "intervention_needed": True,
                "urgency_level": "unknown",
                "intervention_type": "unknown",
                "specific_issues": ["unknown"],
                "recommended_action": "Recommend failed - manual review needed",
                "rationale": f"Error occurred: {e}"
            }
        
    else:
        # Fall back to original LLM-based assessment
        print("ML prediction failed, using LLM assessment")
        session_info = agent.session_procedures.get(session_num, {})
        
        intervention_prompt = f"""
As an expert in group intervention facilitation, assess whether the facilitator needs to intervene
based on the current segment analysis and session context.

SESSION {session_num} CONTEXT:
- Focus: {session_info.get('stage_focus', '')}  
- Expected activities: {', '.join(session_info.get('expected_behaviors', []))}
- Session goals: {session_info.get('key_interactions', '')}


HUMAN ANNOTATION EXAMPLES:
- EXAMPLE 
    
CURRENT SEGMENT TRANSCRIPT:'''
{transcript}
'''

CURRENT SEGMENT ANALYSIS:
{segment_summary}

PREVIOUS CONTEXT:
{' | '.join(previous_summaries[-2:]) if previous_summaries else 'No previous context'}

ENCODED FEATURES:
{json.dumps(encoded_features, indent=2)}

ASSESSMENT CRITERIA:
1. Are members disengaged, disruptive, or off-topic?
2. Is the facilitator missing opportunities to redirect or support?
3. Are session goals being addressed appropriately?
4. Are there substance use or behavioral issues needing attention?
5. Is the group dynamic supportive and productive?

Provide assessment in this JSON format:
{{
    "intervention_needed": True/False,
    "urgency_level": "medium",
    "intervention_type": "type of intervention(s)",
    "specific_issues": ["list", "of", "specific", "issues", "identified"],
    "recommended_action": "concise intervention recommendation",
    "rationale": "explanation of assessment"
}}
"""
        
        try:
            payload = {
                "messages": [{"role": "system", "content": intervention_prompt}],
                "max_tokens": 4096,
                "temperature": 0.2,
                "top_p": 1,
                "stop": []
            }
            response = agent.client.complete(payload)
            response = response.choices[0].message.content.strip()
            return json_decode(response)
            
        except Exception as e:
            print(f"Error assessing intervention need: {e}")
            return {
                "intervention_needed": False,
                "urgency_level": "unknown",
                "intervention_type": "unknown",
                "specific_issues": ["unknown"],
                "recommended_action": "Assessment failed - manual review needed",
                "rationale": f"Error occurred: {e}"
            }

example_transcript_path = [] 

client = ChatCompletionsClient(
endpoint=ENDPOINT,
credential=AzureKeyCredential(API_KEY),
api_version='2025-04-01-preview'
)

agent = MeetingInterventionAgent(API_KEY, ENDPOINT, MODEL_NAME)
    
"""Process all transcript segments in a directory"""
directory_path = 'transcripts_anonymized/'
# Find all transcript files
transcript_files = []

import sys

file_prefix = sys.argv[1]
encode_only = sys.argv[2] if len(sys.argv) > 2 else 'false'
print(file_prefix)

for file in os.listdir(directory_path):
    if file.startswith(file_prefix):
        transcript_files.append(os.path.join(directory_path, file))

# Sort files by group, session, and time
transcript_files.sort(key=lambda x: parse_filename(os.path.basename(x)))

all_results = []
previous_summary = ""
current_session_key = None


for file_path in transcript_files:
    print(f"Processing: {os.path.basename(file_path)}")
    
    filename = os.path.basename(file_path)
    facilitator, group_num, session_num, start_time, end_time, label = parse_filename(filename)
    session_key = f"G{group_num}_S{session_num}"
    
    # Reset summary context for new sessions
    if session_key != current_session_key:
        previous_summary = ""
        current_session_key = session_key

    # Extract transcript content
    with open(file_path, 'r', encoding='utf-8') as f:
        transcript = f.read()

    if not transcript.strip():
        print(f"skip empty trans")
        continue
    
    encoded_features = encode_features(agent, transcript, session_num, previous_summary)
    processed_features = postprocess_features(encoded_features)
    # Generate segment summary
    time_segment = f"{start_time}-{end_time}"
    
    if encode_only:
        break
    
    segment_summary = generate_segment_summary(agent, transcript, encoded_features, session_num, time_segment)

    # Get previous summaries for this session
    session_key = f"G{group_num}_S{session_num}"
    if session_key not in agent.session_context:
        agent.session_context[session_key] = {"summaries": [], "segments": []}

    previous_summaries = agent.session_context[session_key]["summaries"]
                    
    # Store context for next segment
    agent.session_context[session_key]["summaries"].append(segment_summary)

    intervention_assessment = assess_intervention_need(
                agent, encoded_features, transcript, segment_summary, session_num, 
                previous_summaries, example_transcript_path
            )

    results = {
        "metadata": {
            "filename": filename,
            "facilitator": facilitator,
            "group_number": group_num,
            "session_number": session_num,
            "time_segment": time_segment,
            "start_time": start_time,
            "end_time": end_time,
            "label":label,
        },
        "encoded_features": encoded_features,
        "processed_features": processed_features,
        "segment_summary": None,
        "intervention_assessment": None,
        "transcript_length": len(transcript)
    }

    all_results.append(results)
    previous_summary = results["segment_summary"]

    # Log interventions if needed
    if results["intervention_assessment"]["intervention_needed"]:
        agent.intervention_log.append({
            "timestamp": datetime.now().isoformat(),
            "file": filename,
            "assessment": results["intervention_assessment"]
        })


output_file = f"results_{facilitator}_G{group_num}_S{session_num}.json"

# Save results to CSV
save_results_to_csv(agent, all_results, output_file)
with open(output_file, 'w') as fout:
    json.dump(all_results, fout)

# Save intervention log
save_intervention_log(agent, f"intervention_log_{facilitator}_G{group_num}_S{session_num}.json")

print(f"\nProcessing complete!")
print(f"Results saved to: {output_file}")
print(f"Interventions needed: {len(agent.intervention_log)}")

# Print summary
print(f"\nAnalysis Summary:")
print(f"Total segments processed: {len(all_results)}")