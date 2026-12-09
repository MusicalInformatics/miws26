import partitura as pt
import numpy as np
import string
import random


def randomword(length):
    """
    a random character generator
    """
    letters = string.ascii_lowercase
    return "".join(random.choice(letters) for i in range(length))

def sanitize_chord_progression(prog) -> None:

    prev_soprano = None
    prev_alto = None
    prev_tenor = None
    prev_bass = None

    for chord in prog.chords:

        if len(chord.soprano) == 0:
            chord.soprano = prev_soprano
            chord.alto = prev_alto
            chord.tenor = prev_tenor
            chord.bass = prev_bass
        else:
            prev_soprano = chord.soprano
            prev_alto = chord.alto
            prev_tenor = chord.tenor
            prev_bass = chord.bass


def spell_chords(part, prog, melody_part):
    """
    Write the note names of the chords: a voice that is n scale steps away from
    the melody note has the note name n letters away from it.
    """
    letters = "CDEFGAB"
    # semitones of the natural notes above C
    naturals = dict(zip(letters, (0, 2, 4, 5, 7, 9, 11)))
    melody = melody_part.note_array(include_pitch_spelling=True)
    # the ids end with the voice and the position of the chord, e.g. "_a3"
    notes = {note.id.split("_")[-1]: note for note in part.notes}

    for i, (chord, melody_note) in enumerate(zip(prog.chords, melody)):
        scale = list(chord.whole_scale)
        melody_position = scale.index(melody_note["pitch"])
        for name, voice in zip("satb", ("soprano", "alto", "tenor", "bass")):
            note = notes[f"{name}{i}"]
            midi = int(np.asarray(getattr(chord, voice)).item())
            distance = scale.index(midi) - melody_position
            step = letters[(letters.index(str(melody_note["step"])) + distance) % 7]
            # sharps or flats needed to reach the pitch from the natural note
            alter = (midi - naturals[step] + 6) % 12 - 6
            note.step, note.alter = step, alter
            note.octave = (midi - alter) // 12 - 1


def partFromFourPartProgression(prog, melody_part, key_name=None):
    """
    A score of a chord progression, with the rhythm of the melody: chord i has
    the onset and the duration of note i of the melody.

    Parameters
    ----------
    prog : FourPartProgression
        One chord for each note of the melody.
    melody_part : partitura.score.Part
        The score of the melody.
    key_name : str, optional
        The key of the melody, e.g. "C" or "Am", for the key signature.

    Returns
    -------
    partitura.score.Part
    """
    melody = melody_part.note_array()
    if len(prog.chords) != len(melody):
        raise ValueError("There has to be one chord for each note of the melody")
    sanitize_chord_progression(prog)

    part = pt.score.Part(
        "P0",
        "part from progression",
        quarter_duration=int(melody_part.quarter_duration_map(0)),
    )
    part.add(pt.score.Clef(1, "G", line=2, octave_change=0), start=0)
    part.add(pt.score.Clef(2, "F", line=4, octave_change=0), start=0)
    if key_name is not None:
        part.add(
            pt.score.KeySignature(*pt.utils.music.key_name_to_fifths_mode(key_name)),
            start=0,
        )
    # the same time signatures and measures as the melody
    for ts in melody_part.iter_all(pt.score.TimeSignature):
        part.add(pt.score.TimeSignature(ts.beats, ts.beat_type), start=ts.start.t)
    for measure in melody_part.iter_all(pt.score.Measure):
        part.add(
            pt.score.Measure(number=measure.number, name=measure.name),
            start=measure.start.t,
            end=measure.end.t,
        )

    part_id = "".join(np.random.randint(0, 10, 4).astype(str))
    for i, (chord, note) in enumerate(zip(prog.chords, melody)):
        if len(chord.soprano) > 0:
            start = int(note["onset_div"])
            end = start + int(note["duration_div"])
            voices = [
                (chord.soprano, "s", 1, 1),
                (chord.alto, "a", 2, 1),
                (chord.tenor, "t", 3, 2),
                (chord.bass, "b", 4, 2),
            ]
            for pitch, letter, voice, staff in voices:
                addnote(
                    pitch, part, voice, start, end, f"{part_id}_{letter}{i}", staff=staff
                )
    # spell the chords from the note names of the melody (a Bb is not an A#)
    spell_chords(part, prog, melody_part)
    # notes that cross a barline are split and tied, and gaps get rests
    pt.score.tie_notes(part)
    pt.score.fill_rests(part)
    return part


def addnote(
    midipitch: int,
    part: pt.score.Part,
    voice: int,
    start: int,
    end: int,
    idx: int,
    staff: int = None,
) -> None:
    """
    adds a single note by midipitch to a part
    """
    # the pitch can be a number or an array with a single number
    midipitch = int(np.asarray(midipitch).item())
    step, alter, octave = pt.utils.music.midi_pitch_to_pitch_spelling(midipitch)
    part.add(
        pt.score.Note(
            id="n{}".format(idx),
            step=step,
            octave=int(octave),
            alter=alter,
            voice=voice,
            staff=staff,
        ),
        start=start,
        end=end,
    )


def addrest(
    part: pt.score.Part,
    voice: int,
    start: int,
    end: int,
    idx: int,
    staff: int = None,
) -> None:
    part.add(
        pt.score.Rest(
            id="n{}".format(idx),
            voice=voice,
            staff=staff,
        ),
        start=start,
        end=end,
    )
