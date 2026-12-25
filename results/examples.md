# Example outputs

20 test couplets chosen with `random.Random(13).sample` from the couplets present in every run. Each line shows its syllable count / the target count. Gold lyrics are not shown.

## 1. `365b6c80316b6207dbaf541c2dc72edf:2`

Keywords: any, always

- line 1: 6 syllables, stress at 6
- line 2: 7 syllables, stress at 5 7

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 6/6 ✓ | (not shown) — 7/7 ✓ |
| Plain | any time you wanna hold me — 8/6 ✗ | i will always be with you — 7/7 ✓ |
| Decoding-time | and any time you feel — 6/6 ✓ | that you will always be loved — 7/7 ✓ |
| Training-time | any time you please — 5/6 ✗ | i will always be with you — 7/7 ✓ |
| Both | any time you please oh — 6/6 ✓ | you will always treat me right — 7/7 ✓ |
| Note–lyric pair | anytime you need me — 6/6 ✓ | i will always be with you — 7/7 ✓ |
| Prompted LLM | any road i take — 5/6 ✗ | always leads me back — 5/7 ✗ |

## 2. `3ee01cc92d217c8c044fef85019a671c:1`

Keywords: call, vain

- line 1: 5 syllables, stress at 2, word starts at 2
- line 2: 5 syllables, stress at 4, word starts at 2 3 4 5

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 5/5 ✓ | (not shown) — 5/5 ✓ |
| Plain | you can call me your fool — 6/5 ✗ | nothing is in vain — 5/5 ✓ |
| Decoding-time | you call it in vain — 5/5 ✓ | you call it in vain — 5/5 ✓ |
| Training-time | to call it in vain — 5/5 ✓ | to call it in vain — 5/5 ✓ |
| Both | to call it in vain — 5/5 ✓ | to call it in vain — 5/5 ✓ |
| Note–lyric pair | call it in vain — 4/5 ✗ | call it in vain — 4/5 ✗ |
| Prompted LLM | a call to the vain — 5/5 ✓ | vainly we are all the same — 7/5 ✗ |

## 3. `a3e6aac282a298a3b21f5d6948a690d0:7`

Keywords: space, roof

- line 1: 4 syllables, stress at 1, word starts at 2
- line 2: 3 syllables

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 4/4 ✓ | (not shown) — 3/3 ✓ |
| Plain | on the side of the road — 6/4 ✗ | with no space in the roof — 6/3 ✗ |
| Decoding-time | space between us — 4/4 ✓ | is the roof — 3/3 ✓ |
| Training-time | save room for love — 4/4 ✓ | space the roof — 3/3 ✓ |
| Both | save room for space — 4/4 ✓ | save room for — 3/3 ✓ |
| Note–lyric pair | no room to fly — 4/4 ✓ | space the roof — 3/3 ✓ |
| Prompted LLM | space above my roof — 5/4 ✗ | stars shine bright — 3/3 ✓ |

## 4. `d63094f6e01c598bfba583fbf3098b97:52`

Keywords: turn, around

- line 1: 4 syllables, stress at 2 4, word starts at 2
- line 2: 5 syllables, stress at 4 5, word starts at 2

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 4/4 ✓ | (not shown) — 5/5 ✓ |
| Plain | i turn around — 4/4 ✓ | i turn around — 4/5 ✗ |
| Decoding-time | just turn around — 4/4 ✓ | and leave me alone — 5/5 ✓ |
| Training-time | i turn around — 4/4 ✓ | and i say goodbye — 5/5 ✓ |
| Both | i turn around — 4/4 ✓ | and i say goodbye — 5/5 ✓ |
| Note–lyric pair | i turn around — 4/4 ✓ | i turn around now — 5/5 ✓ |
| Prompted LLM | turn around and see — 5/4 ✗ | look back where you began — 6/5 ✗ |

## 5. `be7de1d3a1ebafd61e477631989be99d:36`

Keywords: way, deep

- line 1: 5 syllables, stress at 3 4
- line 2: 4 syllables, stress at 3

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 5/5 ✓ | (not shown) — 4/4 ✓ |
| Plain | the way you look tonight — 6/5 ✗ | how deep is your love — 5/4 ✗ |
| Decoding-time | way down deep inside — 5/5 ✓ | where the sun goes — 4/4 ✓ |
| Training-time | the way you touch me — 5/5 ✓ | deep inside me — 4/4 ✓ |
| Both | way down deep inside — 5/5 ✓ | i can prove you — 4/4 ✓ |
| Note–lyric pair | the way you touch me — 5/5 ✓ | deep inside me — 4/4 ✓ |
| Prompted LLM | way down the deep — 4/5 ✗ | where silence sleeps — 4/4 ✓ |

## 6. `c7da66bf68f547dfeb9cea3e464f916e:13`

Keywords: avenue, airliner

- line 1: 10 syllables, stress at 3 4 8 9 10, word starts at 5
- line 2: 7 syllables, stress at 2 3 7

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 10/10 ✓ | (not shown) — 7/7 ✓ |
| Plain | on the avenue — 5/10 ✗ | and the airliner — 5/7 ✗ |
| Decoding-time | to the west end along the avenue — 10/10 ✓ | and the airliner zooms past — 7/7 ✓ |
| Training-time | i was walking down the avenue when — 10/10 ✓ | i saw an airliner streak by — 8/7 ✗ |
| Both | on the west side of the bay avenue — 10/10 ✓ | an airliner crashed out side — 7/7 ✓ |
| Note–lyric pair | i was walking down the avenue when — 10/10 ✓ | i saw an airliner flying — 8/7 ✗ |
| Prompted LLM | down the avenue we ran — 7/10 ✗ | through the sky in airliner's hand — 8/7 ✗ |

## 7. `ce420d73fb6b57e105669b88b3544244:40`

Keywords: made, now

- line 1: 6 syllables, stress at 1 2 4, word starts at 2
- line 2: 6 syllables, stress at 3 4, word starts at 5

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 6/6 ✓ | (not shown) — 6/6 ✓ |
| Plain | you made me change my mind and do what — 9/6 ✗ | you did to me now i have to do is — 10/6 ✗ |
| Decoding-time | made by the love you give — 6/6 ✓ | now i know why you cry — 6/6 ✓ |
| Training-time | made a better place now — 6/6 ✓ | made a better place now — 6/6 ✓ |
| Both | made by the stars tonight — 6/6 ✓ | now the world turns so fast — 6/6 ✓ |
| Note–lyric pair | you made my dreams come true — 6/6 ✓ | now you took my heart away — 7/6 ✗ |
| Prompted LLM | made now is the time — 5/6 ✗ | to face what's true — 4/6 ✗ |

## 8. `266a689514f1fb311bdeee300c9fc181:14`

Keywords: one, eternity

- line 1: 8 syllables, stress at 1 8
- line 2: 10 syllables, stress at 3 6, word starts at 4 7

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 8/8 ✓ | (not shown) — 10/10 ✓ |
| Plain | one thousand deaths — 4/8 ✗ | in the span of an eternity — 9/10 ✗ |
| Decoding-time | one thousand one hundred and one — 8/8 ✓ | days of love in the span of a thousand — 10/10 ✓ |
| Training-time | let there be peace on earth let it — 8/8 ✓ | begin with me one day is eternity — 11/10 ✗ |
| Both | one thousand one hundred and one — 8/8 ✓ | in the name of love till eternity — 10/10 ✓ |
| Note–lyric pair | let me be the one you run to — 8/8 ✓ | let me be the one you run to eternity — 12/10 ✗ |
| Prompted LLM | one life one breath one chance — 6/8 ✗ | eternity flows through the heart then ends — 10/10 ✓ |

## 9. `9c490ca014fd3843e8944db5cf90daeb:28`

Keywords: live, underwater

- line 1: 5 syllables, stress at 3, word starts at 5
- line 2: 8 syllables, stress at 1 4 5 8, word starts at 2

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 5/5 ✓ | (not shown) — 8/8 ✓ |
| Plain | i live underwater — 6/5 ✗ | i live underwater — 6/8 ✗ |
| Decoding-time | we could live like this — 5/5 ✓ | for as long as the water lives — 8/8 ✓ |
| Training-time | i want to live out — 5/5 ✓ | like a fish in the underwater — 9/8 ✗ |
| Both | i want to live out — 5/5 ✓ | day and night underwater yeah — 8/8 ✓ |
| Note–lyric pair | living in a house — 5/5 ✓ | underwater living in a house — 9/8 ✗ |
| Prompted LLM | live in the deep — 4/5 ✗ | underwater dreams i keep — 7/8 ✗ |

## 10. `2e5dd1fea3f829100dc7cec7fa8fb50c:25`

Keywords: knows, holds

- line 1: 3 syllables, stress at 1, word starts at 2
- line 2: 4 syllables, stress at 4

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 3/3 ✓ | (not shown) — 4/4 ✓ |
| Plain | who knows when we shall meet again — 8/3 ✗ | in heaven or on earth or in both — 9/4 ✗ |
| Decoding-time | kinds of things — 3/3 ✓ | she knows she holds — 4/4 ✓ |
| Training-time | someone knows — 3/3 ✓ | how to hold you — 4/4 ✓ |
| Both | yes she knows — 3/3 ✓ | she holds the key — 4/4 ✓ |
| Note–lyric pair | who knows why — 3/3 ✓ | but she holds me — 4/4 ✓ |
| Prompted LLM | knows the world in its hands — 6/3 ✗ | holds every secret deep — 7/4 ✗ |

## 11. `a03f747b01ff5ad3ff98f8835715b66e:19`

Keywords: stood, way

- line 1: 7 syllables, stress at 2 5, word starts at 5
- line 2: 4 syllables, stress at 2 3, word starts at 4

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 7/7 ✓ | (not shown) — 4/4 ✓ |
| Plain | we stood in the rain — 5/7 ✗ | way back in the day — 5/4 ✗ |
| Decoding-time | i stood at the riverbed — 7/7 ✓ | and watched the way — 4/4 ✓ |
| Training-time | i stood on tiptoe to reach you — 8/7 ✗ | i went my way — 4/4 ✓ |
| Both | i stood at my window sill — 7/7 ✓ | and looked way down — 4/4 ✓ |
| Note–lyric pair | i stood at my window frame — 7/7 ✓ | and looked that way — 4/4 ✓ |
| Prompted LLM | stood by the shore so far — 6/7 ✗ | way back in time i'm torn — 6/4 ✗ |

## 12. `185f82741ded6789d3bb3509468a3e9b:48`

Keywords: pulled, drums

- line 1: 6 syllables, stress at 3 6
- line 2: 6 syllables, stress at 3 6

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 6/6 ✓ | (not shown) — 6/6 ✓ |
| Plain | you pulled the trigger — 5/6 ✗ | and the drums were beating — 6/6 ✓ |
| Decoding-time | i was pulled by the sound — 6/6 ✓ | of the drums in the street — 6/6 ✓ |
| Training-time | you pulled the strings of life — 6/6 ✓ | and played the drums of life — 6/6 ✓ |
| Both | she was pulled on the drums — 6/6 ✓ | she was pulled on the drums — 6/6 ✓ |
| Note–lyric pair | pulled up by the sound of — 6/6 ✓ | the drums in the street — 5/6 ✗ |
| Prompted LLM | pulled by the drums — 4/6 ✗ | beat in my bones — 4/6 ✗ |

## 13. `cac928262e91bfe0cd7219525736a2e4:9`

Keywords: get, kick

- line 1: 6 syllables, stress at 3 5 6
- line 2: 4 syllables, stress at 4

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 6/6 ✓ | (not shown) — 4/4 ✓ |
| Plain | get up on your feet yeah — 6/6 ✓ | step to the kick — 4/4 ✓ |
| Decoding-time | get up on your feet yeah — 6/6 ✓ | step to the kick — 4/4 ✓ |
| Training-time | get up on your feet yeah — 6/6 ✓ | get up and kick — 4/4 ✓ |
| Both | get up on your feet yeah — 6/6 ✓ | get up and kick — 4/4 ✓ |
| Note–lyric pair | get up on your feet yeah — 6/6 ✓ | kick up your heels — 4/4 ✓ |
| Prompted LLM | get your feet in the water — 7/6 ✗ | kick the world and let it go — 7/4 ✗ |

## 14. `2b7cb845cc0e910c8e95f4433329b38b:33`

Keywords: heard, deserving

- line 1: 10 syllables, stress at 7
- line 2: 9 syllables

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 10/10 ✓ | (not shown) — 9/9 ✓ |
| Plain | i heard it through the grapevine — 7/10 ✗ | you deserve a better man than me — 9/9 ✓ |
| Decoding-time | oh i heard it through the grapevine baby — 10/10 ✓ | you deserve a better man than me — 9/9 ✓ |
| Training-time | i heard a voice and it was commanding — 10/10 ✓ | it sounded so commanding and deserving — 11/9 ✗ |
| Both | i heard it through the grapevine and it was — 10/10 ✓ | a good thing i did was deserving — 9/9 ✓ |
| Note–lyric pair | i heard it through the grapevine oh yeah — 9/10 ✗ | someone was telling me it was deserving — 11/9 ✗ |
| Prompted LLM | they said i was not heard — 6/10 ✗ | but i knew i was deserving — 8/9 ✗ |

## 15. `9846ec34be30a422c1d5d9fc89a9ecbb:21`

Keywords: baby, woo

- line 1: 9 syllables, stress at 2 8 9, word starts at 2 8 9
- line 2: 9 syllables, stress at 1 2 8 9, word starts at 8 9

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 9/9 ✓ | (not shown) — 9/9 ✓ |
| Plain | baby just come to me — 6/9 ✗ | woo oh yeah — 3/9 ✗ |
| Decoding-time | oh oh oh baby woo me night long — 9/9 ✓ | oh oh oh baby woo me night long — 9/9 ✓ |
| Training-time | baby i love a rainy night — 8/9 ✗ | well i love a rainy night baby — 9/9 ✓ |
| Both | my baby just called and said hi oh — 9/9 ✓ | my baby just called and said woo oh — 9/9 ✓ |
| Note–lyric pair | baby just come to me baby woo — 9/9 ✓ | baby just come to me baby woo — 9/9 ✓ |
| Prompted LLM | woo baby i'm in love with you — 8/9 ✗ | woo baby i'm never letting go — 9/9 ✓ |

## 16. `ae0d88dc3a403de2e7a24a9391824564:48`

Keywords: know, stay

- line 1: 5 syllables, stress at 2 4
- line 2: 5 syllables, word starts at 3

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 5/5 ✓ | (not shown) — 5/5 ✓ |
| Plain | but i know i would stay — 6/5 ✗ | if i could — 3/5 ✗ |
| Decoding-time | i know i feel it — 5/5 ✓ | when you stay with me — 5/5 ✓ |
| Training-time | you know you should stay — 5/5 ✓ | you know you should stay — 5/5 ✓ |
| Both | i know you want me — 5/5 ✓ | if i stay with you — 5/5 ✓ |
| Note–lyric pair | and you know it will — 5/5 ✓ | if you stay with me — 5/5 ✓ |
| Prompted LLM | i know your name — 4/5 ✗ | you know i stay — 4/5 ✗ |

## 17. `16e144edbbbf18aeac681cc94ee611a7:23`

Keywords: face, pretended

- line 1: 4 syllables, stress at 2 4, word starts at 4
- line 2: 8 syllables, stress at 3 6 8, word starts at 4

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 4/4 ✓ | (not shown) — 8/8 ✓ |
| Plain | i saw your face again — 6/4 ✗ | and you pretended to know me — 8/8 ✓ |
| Decoding-time | i saw your face — 4/4 ✓ | and i laughed at the things that you — 8/8 ✓ |
| Training-time | i looked at you — 4/4 ✓ | i saw your face and i pretended — 9/8 ✗ |
| Both | my face to yours — 4/4 ✓ | for so long we pretended that — 8/8 ✓ |
| Note–lyric pair | your face to mine — 4/4 ✓ | pretended to be somebody else — 9/8 ✗ |
| Prompted LLM | face i showed was not the truth — 7/4 ✗ | pretended all the while i lied — 8/8 ✓ |

## 18. `0a10f5c1fd005077bb0c309f2bc94e03:35`

Keywords: life, without

- line 1: 8 syllables, stress at 2 3 4 8
- line 2: 4 syllables, stress at 4

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 8/8 ✓ | (not shown) — 4/4 ✓ |
| Plain | my life without you — 5/8 ✗ | my life without you — 5/4 ✗ |
| Decoding-time | my life without you would be naught — 8/8 ✓ | naught in the world — 4/4 ✓ |
| Training-time | my life without you would be — 7/8 ✗ | empty without you — 5/4 ✗ |
| Both | my life without you in it yeah — 8/8 ✓ | my life oh yeah — 4/4 ✓ |
| Note–lyric pair | this is my life and this is who — 8/8 ✓ | i am without — 4/4 ✓ |
| Prompted LLM | life without a single sound — 7/8 ✗ | echoes in the empty ground — 7/4 ✗ |

## 19. `8340fa4936be15fdc5d67d4947f18e06:8`

Keywords: used, town

- line 1: 6 syllables, stress at 1 5 6, word starts at 2
- line 2: 7 syllables, stress at 1, word starts at 2

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 6/6 ✓ | (not shown) — 7/7 ✓ |
| Plain | i used to call her my town — 7/6 ✗ | i used to call her my town — 7/7 ✓ |
| Decoding-time | used to call this town home — 6/6 ✓ | now that i left it i feel — 7/7 ✓ |
| Training-time | used to live in a house — 6/6 ✓ | now we live in a town — 6/7 ✗ |
| Both | used to be a big town — 6/6 ✓ | now that i found out about — 7/7 ✓ |
| Note–lyric pair | i used to call you mine — 6/6 ✓ | i used to call you the town — 7/7 ✓ |
| Prompted LLM | used to be my town — 5/6 ✗ | used to be my town — 5/7 ✗ |

## 20. `c7adf8b1f6d547cd2d255e2f45f623bf:26`

Keywords: mother, love

- line 1: 5 syllables, stress at 4 5
- line 2: 5 syllables

| System | Line 1 | Line 2 |
|---|---|---|
| Gold (reference) | (not shown) — 5/5 ✓ | (not shown) — 5/5 ✓ |
| Plain | mother mary comes to me — 7/5 ✗ | speaking words of wisdom let it be — 9/5 ✗ |
| Decoding-time | my mother told me — 5/5 ✓ | to love her and me — 5/5 ✓ |
| Training-time | mother mary comes — 5/5 ✓ | to me with her love — 5/5 ✓ |
| Both | when mother said love — 5/5 ✓ | when mother said love — 5/5 ✓ |
| Note–lyric pair | mother mary comes — 5/5 ✓ | speaking words of love — 5/5 ✓ |
| Prompted LLM | mother's arms hold me tight — 6/5 ✗ | love is all i need tonight — 7/5 ✗ |
