package dev.horizonlab.parity;

import com.google.gson.*;
import java.io.*;
import java.nio.file.*;
import com.mojang.serialization.JsonOps;
import net.minecraft.core.Holder;
import net.minecraft.core.registries.*;
import net.minecraft.resources.RegistryOps;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.util.RandomSource;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.enchantment.Enchantment;
import net.minecraft.world.item.enchantment.EnchantmentHelper;
import net.minecraft.world.item.enchantment.ItemEnchantments;
import net.minecraft.core.component.DataComponents;

/**
 * `EnchantmentHelper.processDurabilityChange` (Unbreaking) and
 * `modifyDurabilityToRepairFromXp` (Mending) on a real enchantment registry,
 * one item stack and seeded level random per case. The `#enchantments` line defines more
 * enchantments, whose `match_tool` requirements see the stack of a case through these two,
 * `processAmmoUse` and `getPiercingCount`.
 */
public final class VanillaEnchantDurabilityOracle {
    public static void main(String[] args) throws Exception {
        ParityData.init();
        var allocator = Class.forName("sun.misc.Unsafe");
        var unsafeField = allocator.getDeclaredField("theUnsafe");
        unsafeField.setAccessible(true);
        VanillaBlockUpdateOracle.unsafe = unsafeField.get(null);
        VanillaBlockUpdateOracle.allocate = allocator.getMethod("allocateInstance", Class.class);
        VanillaBlockUpdateOracle.AIR = net.minecraft.world.level.block.Blocks.AIR.defaultBlockState();
        var empty = new JsonObject();
        empty.add("cells", new JsonArray());
        empty.addProperty("seed", 0L);
        var level = VanillaBlockUpdateOracle.build(empty);
        level.registries = ParityData.access;
        level.server.levels = java.util.Map.of(net.minecraft.world.level.Level.OVERWORLD, level);
        VanillaBlockUpdateOracle.set(net.minecraft.world.level.Level.class, level, "random", RandomSource.create(0L));
        var enchantments = ParityData.lookup.lookupOrThrow(Registries.ENCHANTMENT);
        var unbreaking = enchantments.getOrThrow(ResourceKey.create(Registries.ENCHANTMENT, Identifier.parse("minecraft:unbreaking")));
        var mending = enchantments.getOrThrow(ResourceKey.create(Registries.ENCHANTMENT, Identifier.parse("minecraft:mending")));
        var ops = RegistryOps.create(JsonOps.INSTANCE, ParityData.lookup);
        var defined = new java.util.HashMap<String, Holder<Enchantment>>();
        try (var out = new PrintWriter(Files.newBufferedWriter(Path.of(args[1]))); var lines = Files.newBufferedReader(Path.of(args[0]))) {
            String line;
            while ((line = lines.readLine()) != null) {
                if (line.startsWith("#resources ")) continue;
                if (line.startsWith("#enchantments ")) {
                    for (var entry : JsonParser.parseString(line.substring(14)).getAsJsonObject().entrySet())
                        defined.put(entry.getKey(), Holder.direct(Enchantment.DIRECT_CODEC.parse(ops, entry.getValue()).getOrThrow()));
                    continue;
                }
                var f = JsonParser.parseString(line).getAsJsonObject();
                if (f.has("enchantment")) {
                    var enchantment = defined.get(f.get("enchantment").getAsString());
                    var tool = ItemStack.CODEC.parse(ops, f.get("stack")).getOrThrow();
                    var weapon = enchanted(new ItemStack(Items.BOW), enchantment);
                    out.println(switch (f.get("mode").getAsString()) {
                        case "item_damage" -> EnchantmentHelper.processDurabilityChange(level, enchanted(tool, enchantment), 1);
                        case "repair_with_xp" -> EnchantmentHelper.modifyDurabilityToRepairFromXp(level, enchanted(tool, enchantment), 1);
                        case "ammo_use" -> EnchantmentHelper.processAmmoUse(level, weapon, tool, 1);
                        case "projectile_piercing" -> EnchantmentHelper.getPiercingCount(level, weapon, tool);
                        default -> throw new IllegalArgumentException(line);
                    });
                    continue;
                }
                var item = BuiltInRegistries.ITEM.getValue(Identifier.parse(f.get("item").getAsString()));
                var stack = new ItemStack(item);
                stack.set(DataComponents.DAMAGE, f.get("damage").getAsInt());
                String mode = f.get("mode").getAsString();
                if (mode.equals("unbreaking")) {
                    stack.enchant(unbreaking, f.get("level").getAsInt());
                    level.rng = RandomSource.create(f.get("seed").getAsLong());
                    out.println(EnchantmentHelper.processDurabilityChange(level, stack, f.get("amount").getAsInt()));
                } else {
                    stack.enchant(mending, f.get("level").getAsInt());
                    out.println(EnchantmentHelper.modifyDurabilityToRepairFromXp(level, stack, f.get("amount").getAsInt()));
                }
            }
        }
        System.exit(0);
    }

    /** `stack` with one level of `enchantment` in its `enchantments`, also when it is a book. */
    private static ItemStack enchanted(ItemStack stack, Holder<Enchantment> enchantment) {
        var levels = new ItemEnchantments.Mutable(stack.getOrDefault(DataComponents.ENCHANTMENTS, ItemEnchantments.EMPTY));
        levels.set(enchantment, 1);
        stack.set(DataComponents.ENCHANTMENTS, levels.toImmutable());
        return stack;
    }
}
