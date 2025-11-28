import java.io.IOException;
import java.util.*;
import java.nio.file.*;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.*;
import org.apache.hadoop.mapreduce.*;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

public class ShingleJaccardMR {

    // ------------------------------ MAPPER ----------------------------------
    public static class ShingleMapper extends Mapper<LongWritable, Text, Text, IntWritable> {

        int k;  // shingle length
        int docID = 0;

        @Override
        protected void setup(Context context) {
            k = context.getConfiguration().getInt("k", 3); // default k=3
        }

        @Override
        public void map(LongWritable key, Text value, Context context)
                throws IOException, InterruptedException {

            docID++;
            String document = value.toString().toLowerCase().replaceAll("[^a-z ]", "");
            String[] words = document.split("\\s+");

            for (int i = 0; i <= words.length - k; i++) {
                StringBuilder shingle = new StringBuilder();

                for (int j = 0; j < k; j++) {
                    shingle.append(words[i + j]).append(" ");
                }

                context.write(new Text(shingle.toString().trim()), new IntWritable(docID));
            }
        }
    }

    // ------------------------------ REDUCER ----------------------------------
    public static class ShingleReducer extends Reducer<Text, IntWritable, Text, Text> {

        Map<Integer, Integer> docIndex = new HashMap<>();
        int maxDocID = 0;

        @Override
        public void reduce(Text shingle, Iterable<IntWritable> values, Context context)
                throws IOException, InterruptedException {

            Set<Integer> docs = new HashSet<>();
            for (IntWritable v : values) {
                docs.add(v.get());
                if (v.get() > maxDocID)
                    maxDocID = v.get();
            }

            int[] row = new int[maxDocID + 1];
            for (int doc : docs)
                row[doc] = 1;

            StringBuilder sb = new StringBuilder();
            for (int i = 1; i <= maxDocID; i++) {
                sb.append(row[i]).append(" ");
            }

            context.write(shingle, new Text(sb.toString().trim()));
        }
    }

    // ------------------------------- DRIVER -----------------------------------
    public static void main(String[] args) throws Exception {

        Configuration conf = new Configuration();
        conf.setInt("k", Integer.parseInt(args[2])); // custom k

        Job job = Job.getInstance(conf, "Shingle Jaccard Similarity");
        job.setJarByClass(ShingleJaccardMR.class);

        job.setMapperClass(ShingleMapper.class);
        job.setReducerClass(ShingleReducer.class);

        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(Text.class);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(IntWritable.class);

        FileInputFormat.addInputPath(job, new Path(args[0]));  // input file
        FileOutputFormat.setOutputPath(job, new Path(args[1])); // output folder

        job.waitForCompletion(true);

        // ------------------ After MapReduce: Compute Jaccard ------------------
        System.out.println("\n--- Calculating Jaccard Similarity ---\n");

        List<String> lines = Files.readAllLines(Paths.get(args[1] + "/part-r-00000"));

        Map<Integer, Set<String>> docShingles = new HashMap<>();

        int docCount = 0;
        for (String line : lines) {
            String[] parts = line.split("\\t");
            String shingle = parts[0];
            String[] flags = parts[1].trim().split(" ");

            for (int i = 0; i < flags.length; i++) {
                if (flags[i].equals("1")) {
                    docShingles.computeIfAbsent(i + 1, x -> new HashSet<>()).add(shingle);
                    docCount = Math.max(docCount, i + 1);
                }
            }
        }

        for (int i = 1; i <= docCount; i++) {
            for (int j = i + 1; j <= docCount; j++) {

                Set<String> A = docShingles.getOrDefault(i, new HashSet<>());
                Set<String> B = docShingles.getOrDefault(j, new HashSet<>());

                int intersection = 0;

                for (String s : A) {
                    if (B.contains(s))
                        intersection++;
                }

                int union = A.size() + B.size() - intersection;

                double jaccard = (union == 0) ? 0 : (double) intersection / union;
                double distance = 1 - jaccard;

                System.out.println("Documents: " + i + " & " + j);
                System.out.println("Jaccard Similarity: " + jaccard);
                System.out.println("Jaccard Distance : " + distance);
                System.out.println("----------------------------------");
            }
        }
    }
}
