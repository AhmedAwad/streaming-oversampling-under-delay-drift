package moa.tasks;

import com.github.javacliparser.FileOption;
import com.github.javacliparser.FloatOption;
import com.github.javacliparser.IntOption;
import com.github.javacliparser.StringOption;
import com.yahoo.labs.samoa.instances.Attribute;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.core.InstanceExample;
import moa.core.ObjectRepository;
import moa.streams.InstanceStream;
import moa.streams.generators.SEAGenerator;
import moa.streams.generators.SineGenerator;

import java.io.FileOutputStream;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * GenerateMultiDriftStream
 *
 * Generates a MULTI-DRIFT synthetic binary stream (SEA or SINE) with a fixed class
 * imbalance, and writes it to a standard ARFF file. Built for the revision addressing
 * reviewer point R1(b): the original synthetic streams each had a single mid-point drift.
 *
 * Design:
 *   - One base generator instance per CONCEPT segment (e.g. SEA functions 1;2;3;4 → 4
 *     concepts, 3 drifts). Concepts switch at the given drift positions.
 *   - Abrupt drift (driftWidth = 0): hard switch at each position.
 *   - Gradual drift (driftWidth W > 0): over [pos-W/2, pos+W/2) the probability of drawing
 *     from the new concept rises linearly from 0 to 1.
 *   - IMBALANCE by REJECTION SAMPLING on the emitted class: the target class for each
 *     instance is drawn Bernoulli(minorityRatio); the active concept is then sampled until
 *     it yields that class. This fixes the class prior P(y) exactly while the decision
 *     boundary P(y|x) shifts at each drift — i.e. pure posterior (P(y|x)) drift.
 *
 * Invoke via the shaded jar, e.g.:
 *   java -cp target/echo-1.0.0.jar moa.tasks.GenerateMultiDriftStream \
 *        -g SEA -c "1;2;3;4" -p "25000;50000;75000" -w 0 -n 100000 \
 *        -r 0.1 -m 1 -i 1 -o out/sea_1,9.arff
 */
public class GenerateMultiDriftStream extends ClassificationMainTask {

    private static final long serialVersionUID = 1L;

    @Override
    public String getPurposeString() {
        return "Generate a multi-drift imbalanced synthetic stream (SEA/SINE) and write it to ARFF.";
    }

    public StringOption generatorOption = new StringOption(
            "generator", 'g', "Base generator family: SEA or SINE.", "SEA");

    public StringOption functionsOption = new StringOption(
            "functions", 'c',
            "Semicolon-separated concept function ids (1..4), one per segment. "
            + "K functions give K-1 drifts.",
            "1;2;3;4");

    public StringOption positionsOption = new StringOption(
            "positions", 'p',
            "Semicolon-separated drift centre positions (instances). Must be "
            + "(#functions - 1) strictly increasing values.",
            "25000;50000;75000");

    public IntOption driftWidthOption = new IntOption(
            "driftWidth", 'w',
            "Gradual drift width in instances (0 = abrupt).", 0, 0, Integer.MAX_VALUE);

    public IntOption numInstancesOption = new IntOption(
            "numInstances", 'n', "Total instances to generate.", 100000, 1, Integer.MAX_VALUE);

    public FloatOption minorityRatioOption = new FloatOption(
            "minorityRatio", 'r',
            "Target fraction of the minority class (e.g. 0.1 for 1:9).", 0.1, 0.0, 1.0);

    public IntOption minorityClassOption = new IntOption(
            "minorityClass", 'm',
            "Class index (0 or 1) that is the minority.", 1, 0, 1);

    public IntOption seedOption = new IntOption(
            "seed", 'i',
            "Random seed (controls instance generation and the class-prior draw).", 1);

    public IntOption noiseOption = new IntOption(
            "noisePercentage", 'e',
            "SEA label-noise percentage (ignored by SINE). 0 = clean concepts.", 0, 0, 100);

    public StringOption relationOption = new StringOption(
            "relation", 'R', "ARFF @relation name.", "multidrift");

    public FileOption outputFileOption = new FileOption(
            "outputFile", 'o', "Output ARFF file path.", "stream.arff", "arff", true);

    public static void main(String[] args) throws Exception {
        GenerateMultiDriftStream task = new GenerateMultiDriftStream();
        if (args.length > 0) {
            task.getOptions().setViaCLIString(String.join(" ", args));
        }
        task.prepareForUse();
        System.out.println(task.doMainTask(new NullMonitor(), null));
    }

    @Override
    public Object doMainTask(TaskMonitor monitor, ObjectRepository repository) {
        try {
            return generate(monitor);
        } catch (Exception e) {
            throw new RuntimeException("GenerateMultiDriftStream failed: " + e.getMessage(), e);
        }
    }

    @Override
    public Class<?> getTaskResultType() {
        return String.class;
    }

    // ── Parsing helpers ─────────────────────────────────────────────────────────

    static int[] parseInts(String s) {
        List<Integer> out = new ArrayList<>();
        for (String p : s.split(";")) {
            String t = p.trim();
            if (!t.isEmpty()) out.add(Integer.parseInt(t));
        }
        int[] d = new int[out.size()];
        for (int i = 0; i < d.length; i++) d[i] = out.get(i);
        return d;
    }

    // ── Concept construction ─────────────────────────────────────────────────────

    InstanceStream makeConcept(String gen, int function, int seed) {
        if (gen.equalsIgnoreCase("SEA")) {
            SEAGenerator g = new SEAGenerator();
            g.functionOption.setValue(function);
            g.instanceRandomSeedOption.setValue(seed);
            g.noisePercentageOption.setValue(noiseOption.getValue());
            g.prepareForUse();
            return g;
        } else if (gen.equalsIgnoreCase("SINE")) {
            SineGenerator g = new SineGenerator();
            g.functionOption.setValue(function);
            g.instanceRandomSeedOption.setValue(seed);
            g.prepareForUse();
            return g;
        }
        throw new IllegalArgumentException("Unknown generator '" + gen + "' (use SEA or SINE).");
    }

    /** Draw from a concept until it emits the desired class; returns that instance. */
    static Instance drawClass(InstanceStream concept, int targetClass) {
        for (int attempt = 0; attempt < 10_000_000; attempt++) {
            Instance inst = ((InstanceExample) concept.nextInstance()).getData();
            if ((int) inst.classValue() == targetClass) return inst;
        }
        throw new RuntimeException("Rejection sampling could not find class " + targetClass
                + " — check the generator/ratio.");
    }

    // ── Generation ───────────────────────────────────────────────────────────────

    String generate(TaskMonitor monitor) throws Exception {
        String gen       = generatorOption.getValue();
        int[]  functions = parseInts(functionsOption.getValue());
        int[]  positions = positionsOption.getValue().trim().isEmpty()
                ? new int[0] : parseInts(positionsOption.getValue());
        int    width     = driftWidthOption.getValue();
        int    n         = numInstancesOption.getValue();
        double ratio     = minorityRatioOption.getValue();
        int    minority  = minorityClassOption.getValue();
        int    seed      = seedOption.getValue();
        String outPath   = outputFileOption.getValue();

        if (positions.length != functions.length - 1) {
            throw new IllegalArgumentException("Need (#functions - 1) positions; got "
                    + positions.length + " positions for " + functions.length + " functions.");
        }
        for (int i = 1; i < positions.length; i++) {
            if (positions[i] <= positions[i - 1]) {
                throw new IllegalArgumentException("Drift positions must be strictly increasing.");
            }
        }

        // One concept generator per segment, each independently seeded.
        InstanceStream[] concepts = new InstanceStream[functions.length];
        for (int i = 0; i < functions.length; i++) {
            concepts[i] = makeConcept(gen, functions[i], seed + 1 + i);
        }
        InstancesHeader header = concepts[0].getHeader();
        int classIdx  = header.classIndex();
        int majority  = 1 - minority;

        Random classRng = new Random(seed * 2_654_435_761L);        // class-prior draws
        Random driftRng = new Random(seed * 40_503L + 17);          // gradual transition draws

        new java.io.File(outPath).getParentFile().mkdirs();
        long produced = 0, minorityCount = 0;

        try (PrintStream out = new PrintStream(new FileOutputStream(outPath, false))) {
            writeArffHeader(out, header, relationOption.getValue());

            for (long t = 0; t < n; t++) {
                int concept = activeConcept(t, positions, width, driftRng);
                int targetClass = (classRng.nextDouble() < ratio) ? minority : majority;
                if (targetClass == minority) minorityCount++;
                Instance inst = drawClass(concepts[concept], targetClass);
                writeArffRow(out, inst, header, classIdx);
                produced++;
            }
        }

        double achieved = produced == 0 ? 0 : (double) minorityCount / produced;
        String summary = String.format(
                "Wrote %d instances to %s | generator=%s functions=%s drifts@%s width=%d | "
                + "minority(class %d)=%.4f (target %.4f)",
                produced, outPath, gen, functionsOption.getValue(),
                positionsOption.getValue(), width, minority, achieved, ratio);
        System.out.println(summary);
        return summary;
    }

    /**
     * Active concept index at time t. Abrupt (width 0): step at each position. Gradual:
     * within [pos-W/2, pos+W/2) choose the newer concept with linearly rising probability.
     * Positions are non-overlapping for the intended quartile spacing, so at most one
     * transition is active at any t.
     */
    static int activeConcept(long t, int[] positions, int width, Random driftRng) {
        int concept = 0;
        for (int k = 0; k < positions.length; k++) {
            long centre = positions[k];
            if (width <= 0) {
                if (t >= centre) concept = k + 1;
            } else {
                long start = centre - width / 2L;
                long end   = centre + width / 2L;
                if (t >= end) {
                    concept = k + 1;
                } else if (t >= start) {
                    double pNew = (double) (t - start) / width;
                    concept = (driftRng.nextDouble() < pNew) ? (k + 1) : k;
                }
            }
        }
        return concept;
    }

    // ── ARFF writing ─────────────────────────────────────────────────────────────

    static void writeArffHeader(PrintStream out, InstancesHeader header, String relation) {
        out.println("@relation " + relation);
        out.println();
        int classIdx = header.classIndex();
        for (int i = 0; i < header.numAttributes(); i++) {
            Attribute a = header.attribute(i);
            if (i == classIdx) {
                StringBuilder sb = new StringBuilder();
                for (int v = 0; v < a.numValues(); v++) {
                    if (v > 0) sb.append(",");
                    sb.append(a.value(v));
                }
                out.println("@attribute " + a.name() + " {" + sb + "}");
            } else {
                out.println("@attribute " + a.name() + " numeric");
            }
        }
        out.println();
        out.println("@data");
    }

    static void writeArffRow(PrintStream out, Instance inst, InstancesHeader header, int classIdx) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < header.numAttributes(); i++) {
            if (i > 0) sb.append(",");
            if (i == classIdx) {
                sb.append(header.attribute(classIdx).value((int) inst.classValue()));
            } else {
                sb.append(Double.toString(inst.value(i)));
            }
        }
        out.println(sb);
    }
}
