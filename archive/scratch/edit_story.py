story = """Clara spent her days among fragments of forgotten centuries. Her shop, wedged into a crooked wynd off Edinburgh’s Royal Mile, smelled of beeswax, dried lavender, and the comforting vanilla of aged rag paper. Outside, the North Sea wind rattled the leaded glass and chased amber leaves down the cobblestones; inside, under the warm pool of low-slung lamps, time moved only when Clara turned the page of an atlas or pared down a strip of bookbinder’s calfskin.

For seven months, Julian had appeared every Thursday at twenty past four. 

He was an architect involved in restoring the Georgian terraces across the valley in the New Town. He was tall, with a quiet carriage, habitually wearing a dark wool coat smelling of autumn rain and cedarwood. There was always a fine grey ghosting of graphite on his left thumb.

Their transactions were brief. Julian would browse the drawers with reverence, eventually selecting a single, modest item: a sheet of marbled paper with peacock swirls, a pot of walnut ink, a bone folder, or a reel of linen thread. They spoke of polite, gentle things—the stubbornness of Scottish sandstone, the persistent haar creeping over the Firth of Forth, the draft whistling under her door.

Yet Clara lived the intervening days in anticipation of those twenty minutes. She knew the precise timbre of his voice, low and gentle, and the way his grey-green eyes lingered never entirely on the merchandise. When she wrapped his purchases in brown parcel paper and tied the twine, she would feel his gaze resting upon her hands, heavy with an unspoken tenderness that made her pulse quicken.

Then came the final Thursday of November.

By four o’clock, the sky had bruised into night. Sleet began to lash the stone gargoyles overhead, turning the steep wynd into a treacherous river of slush. Clara tended the paraffin heater and watched the carriage clock on the mantelpiece. 

Four-twenty passed. Then five. 

At half past five, the street was deserted. A dull, hollow ache bloomed in Clara’s chest—an absurdity, she told herself, for a man whose surname she did not even know. Still, her fingers felt numb as she began dousing the lamps. 

At ten to six, as she took down her heavy tweed coat, the bell above the door gave a violent, frantic clang.

Julian stood on the threshold, chest heaving, his coat sodden and plastered to his shoulders. Rain dripped from his dark hair, pooling on the floorboards. Tucked beneath his arm was an umbrella wrenched inside-out by the gale.

"You're still here," he breathed.

Clara gripped her scarf, her heart knocking against her ribs. "You're soaked through. Come in."

He stepped inside, shutting the storm behind him. In the hush of the shop, the sound of his ragged breathing filled the air. 

"I was in Glasgow," he said, speaking in hurried, tumbling phrases unlike his usual measured cadence. "A signal failure on the viaduct. The train sat for hours. When we reached Haymarket, the buses were off. I ran all the way from the West End. I thought—I was terrified I'd find a locked door and a dark window."

"Julian," Clara said softly, the name sliding from her lips with a natural intimacy that startled them both. "The shop opens tomorrow at nine. You didn't need to run through a gale for paper."

He looked at her, stripping away every shred of reserve he had worn like armor for seven months.

"I didn't come for paper, Clara. I haven't needed paper since April."

He reached into his breast pocket and drew out an envelope protected inside an oilcloth pouch. His fingers were red with cold, trembling slightly as he laid it upon the scarred mahogany counter.

"My flat in Stockbridge is drowning in marbled sheets," he confessed, a faint, self-deprecating smile touching his lips. "Rolls of linen cord I don't know how to knot. I bought them because I was a coward. Because I didn't know how else to stand in this room and talk to you without imposing. And I was afraid that if I simply asked for an evening of your company, you might say no, and I would lose the right to come here at all."

Clara stared at him, the quiet between them filled with the steady drumming of sleet against glass. Slowly, she opened the envelope.

Inside lay a hand-drawn map of the city, drafted in the walnut ink she had sold him. It traced a wandering path through Dean Village, past dripping stone arches and the rushing Water of Leith, terminating at a small cellar tavern marked with a drawn candle: *Warm soup. Hot cider. An open hearth.*

Below it, in his neat hand, was written: *Will you walk with me?*

Clara looked up. His eyes searched hers, vulnerable and entirely unguarded.

A slow warmth uncoiled in her chest, driving away the chill of the Scottish night. She reached across the counter, placing her warm hand over his cold, graphite-smudged fingers. 

"The weather is dreadful, Julian," she whispered, her smile luminous in the amber gloom. 

His face fell slightly, before she lifted her coat.

"Which means," Clara continued, looping her woollen scarf around her neck, "we had better walk very close together."
"""

words = story.strip().split()
print("Words:", len(words))
with open("final_story.txt", "w") as f:
    f.write(story.strip())
