"""Read a dropped item's saved fields before the tick removes its empty stack."""

GROUP = 'emptied item entity save'


def cases(cmd, setup):
    item = '@e[type=item,tag=emptied_item_save,limit=1]'
    return [
        *setup('/summon item 7.5 220 9.5 {Item:{id:"minecraft:stone",count:2},'
               'NoGravity:1b,PickupDelay:32767s,Tags:["emptied_item_save"]}'),
        cmd(f'/data get entity {item} Item'),
        cmd(f'/item replace entity {item} contents with minecraft:air'),
        cmd(f'/data get entity {item} Item'),
        cmd(f'/data get entity {item}'),
        *setup(f'/kill {item}'),
    ]
