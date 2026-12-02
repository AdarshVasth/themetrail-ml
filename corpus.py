"""Original sentence fragments; generated notes may be redistributed under MIT."""
from itertools import product
import numpy as np
import pandas as pd

FRAGMENTS = {
'gardening': [
 ['We planted tomato seedlings in raised garden beds.', 'The garden group spread compost around young roots.', 'Volunteers watered vegetable plants before the warm afternoon.', 'We checked the soil beside our herb seedlings.', 'The gardeners moved flower pots into gentle sunlight.'],
 ['Mulch kept the soil moist near the growing plants.', 'A compost bucket supplied nutrients for the vegetable patch.', 'New leaves appeared after careful watering and pruning.', 'The roots needed space beneath the fresh potting soil.', 'Garden tools helped loosen soil without damaging seedlings.'],
 ['Next week we will inspect the plants and refill the watering cans.', 'We saved seeds for another season in the garden.', 'The group planned a compost and soil workshop.', 'Everyone compared leaf growth across the vegetable beds.', 'Our notes listed sunlight, watering and healthy roots.']],
'cycling': [
 ['The cycling group checked bicycle tires before the ride.', 'We adjusted the bicycle brakes beside the cycle path.', 'Riders practiced safe turns on the quiet cycling route.', 'The bike workshop cleaned chains and checked wheel spokes.', 'We planned a bicycle ride along the marked trail.'],
 ['A loose chain made pedaling difficult on the uphill section.', 'Fresh tire pressure improved the bicycle ride on rough ground.', 'The riders tested helmets and signals before crossing roads.', 'Brake pads needed attention before the next cycling trip.', 'The route map showed steep climbs and a safe bike lane.'],
 ['Next time the riders will carry a pump and puncture kit.', 'The cycling notes recorded distance, gears and tire pressure.', 'Everyone practiced hand signals before leaving on bicycles.', 'We compared bicycle gears for the long uphill ride.', 'The bike group finished by checking brakes and chains.']],
'coding': [
 ['The coding club wrote Python functions for a small application.', 'We debugged a JavaScript function in the programming workshop.', 'Developers reviewed a code change before merging the branch.', 'The software group added unit tests for a parsing function.', 'We used Git branches while building a simple web program.'],
 ['A failing test exposed an error in the input parser.', 'The code review suggested clearer variable names and smaller functions.', 'A Python loop produced the wrong result for an empty list.', 'The developer traced a bug through the application logs.', 'New unit tests checked edge cases in the program.'],
 ['The coding notes explained how to reproduce and fix the bug.', 'Everyone committed the tested code to the Git repository.', 'We planned another programming session on functions and tests.', 'The software workshop ended with a short code review.', 'Our next task is to refactor the parser and rerun tests.']],
'music': [
 ['The music group rehearsed a melody with guitar and keyboard.', 'We practiced rhythm patterns before the evening music rehearsal.', 'Singers warmed up their voices beside the piano.', 'The band tuned guitars and arranged a short musical piece.', 'The choir practiced harmony during the music workshop.'],
 ['A steady drum rhythm helped the singers keep time.', 'The guitarist slowed the melody to practice difficult chords.', 'Piano notes supported the choir harmony in the chorus.', 'The band repeated a rhythm pattern with softer percussion.', 'Singers listened carefully to pitch and breathing between phrases.'],
 ['Next rehearsal will combine the melody, harmony and drum parts.', 'The music notes listed chords, tempo and the chorus order.', 'Everyone practiced the final verse with guitar accompaniment.', 'We planned a small concert after another music rehearsal.', 'The choir finished with a gentle piano and vocal harmony.']]
}


def make_corpus():
    rng=np.random.default_rng(23)
    rows=[]
    for theme,parts in FRAGMENTS.items():
        combinations=list(product(range(5),repeat=3))
        chosen=rng.choice(len(combinations),50,replace=False)
        for j,index in enumerate(chosen):
            a,b,c=combinations[index]
            rows.append({'note_id':f'{theme}-{j:02d}','text':' '.join([parts[0][a],parts[1][b],parts[2][c]]),
                         'theme':theme,'split':'train' if j<40 else 'test'})
    data=pd.DataFrame(rows)
    return data[data.split=='train'].reset_index(drop=True),data[data.split=='test'].reset_index(drop=True)
