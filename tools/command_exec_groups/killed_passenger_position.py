"""A dead rider's retained save entry uses the mount's horizontal position."""

GROUP = 'killed passenger position'


def cases(cmd, setup):
    rider = '@e[type=pig,tag=killed_passenger_rider,limit=1]'
    mount = '@e[type=item,tag=killed_passenger_mount,limit=1]'
    return [
        *setup('/summon pig 8.5 222 10.5 {NoAI:1b,Tags:["killed_passenger_rider"]}',
               '/summon item 12.5 224 14.5 {Item:{id:"minecraft:stone",count:1},'
               'NoGravity:1b,PickupDelay:32767s,Tags:["killed_passenger_mount"]}'),
        cmd(f'/ride {rider} mount {mount}', expect_result=1),
        cmd(f'/data get entity {mount} Passengers[0].Pos', expect_result=3),
        cmd(f'/kill {rider}', expect_result=1),
        cmd(f'/data get entity {mount} Passengers[0].Pos', expect_result=3),
        *setup(f'/kill {mount}'),
    ]
