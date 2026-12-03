"""Explicit annotation mask: absent XML frame != annotated empty frame.

The tracker always advances on ALL original images. Only evaluation exports are
masked. No renumbering, interpolation, or insertion of false negative examples.
"""
from pathlib import Path
import json
from pilot import write_mot, evaluate, trackeval

def export_scored(gtfolder, trackerfolder, sequence, gt, predictions, length):
    scored = set(gt)  # includes entries whose GT list is explicitly empty
    if not scored <= set(range(1,length+1)):
        raise ValueError('GT outside original timeline')
    if set(predictions) != set(range(1,length+1)):
        raise ValueError('Predictions must cover ALL original frame numbers, even empty outputs')
    masked = {t:predictions[t] for t in range(1,length+1) if t in scored}
    write_mot(Path(gtfolder)/sequence/'gt/gt.txt',gt,True)
    write_mot(Path(trackerfolder)/'data'/(sequence+'.txt'),masked)
    mask = dict(sequence=sequence,original_frame_count=length,
        annotated_frames=sorted(scored),unannotated_frames=sorted(set(range(1,length+1))-scored),
        annotated_empty_frames=sorted(t for t,rows in gt.items() if not rows),
        retained_predictions=sum(len(rows) for rows in masked.values()),
        excluded_predictions=sum(len(predictions[t]) for t in predictions if t not in scored),
        policy='mask both sides, preserve original frame numbers; explicit empty frames stay scored')
    dest=Path(gtfolder)/sequence/'scoring_mask.json';dest.write_text(json.dumps(mask,indent=2)+'\n')
    return mask

def evaluate_counts(gtfolder,trackerfolder,lengths,names):
    results=evaluate(gtfolder,trackerfolder,lengths,names)
    ds=trackeval.datasets.MotChallenge2DBox(dict(GT_FOLDER=str(gtfolder),TRACKERS_FOLDER=str(trackerfolder),
        SKIP_SPLIT_FOL=True,SEQ_INFO=lengths,TRACKERS_TO_EVAL=names,
        DO_PREPROC=False,PRINT_CONFIG=False,BENCHMARK='MOT17',SPLIT_TO_EVAL='train'))
    clear=trackeval.metrics.CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False})
    for row in results:
        data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(row['tracker'],row['sequence']),'pedestrian')
        result=clear.eval_sequence(data)
        row.update({name:int(result[name]) for name in ['CLR_FP','CLR_FN','CLR_TP']})
    return results
