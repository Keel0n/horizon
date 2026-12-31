"""An entity predicate's `components` reads the colours, sound variants and villager types of mobs."""

GROUP = 'predicate mob components'


def cases(cmd, setup):
    """`DataComponentExactPredicate.test` compares with what `Sheep.get`, `Wolf.get` and the others answer."""
    mob = '@e[tag=probe,limit=1]'

    def predicate(components):
        wanted = ','.join(f'"minecraft:{key}":"{value}"' for key, value in components.items())
        return f'{{type:"minecraft:entity_properties",entity:"this",predicate:{{components:{{{wanted}}}}}}}'

    def probe(kind, data, components, other):
        """`kind` has each of `components`, together and with the namespace left out, and none of `other`."""
        summon = f'/summon minecraft:{kind} 6.5 205 6.5 {{Tags:["probe"],NoAI:1b,NoGravity:1b,Silent:1b{data}}}'
        out = setup(summon)
        for each in [{key: value} for key, value in components.items()] + ([components] if len(components) > 1 else []):
            out.append(cmd(f'/execute as {mob} if predicate {predicate(each)}', expect_result=1))
        for key, value in other.items():
            wanted = predicate({**components, key: value})
            out.append(cmd(f'/execute as {mob} unless predicate {wanted}', expect_result=1))
        return out + setup(f'/kill {mob}', '/kill @e[type=item]')

    ops = []
    for kind in ('villager', 'zombie_villager'):
        desert = ',VillagerData:{type:"minecraft:desert",profession:"minecraft:farmer",level:2}'
        ops += probe(kind, desert, {'villager/variant': 'minecraft:desert'}, {'villager/variant': 'minecraft:snow'})
        ops += probe(kind, desert, {'villager/variant': 'desert'}, {'sheep/color': 'white'})
    ops += probe('sheep', ',Color:14b', {'sheep/color': 'red'}, {'sheep/color': 'white', 'shulker/color': 'red'})
    ops += probe('sheep', ',Color:14b,Sheared:1b', {'sheep/color': 'red'}, {'sheep/color': 'white'})
    ops += probe('shulker', ',Color:14b', {'shulker/color': 'red'}, {'shulker/color': 'white', 'sheep/color': 'red'})
    ops += probe('shulker', ',Color:-1b', {'shulker/color': 'white'}, {'shulker/color': 'black'})
    ops += probe('shulker', '', {}, {'shulker/color': 'purple'}) + probe('shulker', '', {}, {'shulker/color': 'white'})
    ops += probe('wolf', ',variant:"minecraft:ashen",CollarColor:11b,sound_variant:"minecraft:sad"',
                 {'wolf/variant': 'minecraft:ashen', 'wolf/collar': 'blue', 'wolf/sound_variant': 'minecraft:sad'},
                 {'wolf/collar': 'red', 'wolf/sound_variant': 'minecraft:classic', 'cat/collar': 'blue'})
    ops += probe('wolf', ',sound_variant:"minecraft:sad"', {'wolf/collar': 'red', 'wolf/sound_variant': 'sad'}, {})
    ops += probe('cat', ',variant:"minecraft:siamese",CollarColor:11b,sound_variant:"minecraft:royal"',
                 {'cat/variant': 'minecraft:siamese', 'cat/collar': 'blue', 'cat/sound_variant': 'minecraft:royal'},
                 {'cat/collar': 'red', 'cat/sound_variant': 'minecraft:classic', 'wolf/collar': 'blue'})
    for kind, sound in (('pig', 'big'), ('cow', 'moody'), ('chicken', 'picky')):
        ops += probe(kind, f',variant:"minecraft:cold",sound_variant:"minecraft:{sound}"',
                     {f'{kind}/variant': 'minecraft:cold', f'{kind}/sound_variant': f'minecraft:{sound}'},
                     {f'{kind}/sound_variant': 'minecraft:classic'})
    ops += probe('mooshroom', '', {}, {'cow/sound_variant': 'minecraft:classic'})
    fish = {'tropical_fish/pattern': 'stripey', 'tropical_fish/base_color': 'orange',
            'tropical_fish/pattern_color': 'gray'}
    # Pattern colour 7, base colour 1, pattern 1 of the large ones (`TropicalFish.packVariant`).
    ops += probe('tropical_fish', ',Variant:117506305', fish,
                 {'tropical_fish/pattern': 'flopper', 'tropical_fish/base_color': 'gray',
                  'tropical_fish/pattern_color': 'orange'})
    return ops
