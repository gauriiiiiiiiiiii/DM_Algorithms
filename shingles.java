import java.io.IOException;
import java.util.*;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.conf.Configured;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.util.Tool;
import org.apache.hadoop.util.ToolRunner;

public class ShingleMatrix extends Configured implements Tool {

    // -----------------------
    //       MAPPER
    // -----------------------
    public static class ShingleMapper extends Mapper<Object, Text, Text, Text> {
        private int k;

        @Override
        protected void setup(Context context) {
            k = context.getConfiguration().getInt("kValue", 2); // default k = 2
        }

        @Override
        public void map(Object key, Text value, Context context)
                throws IOException, InterruptedException {

            String line = value.toString().trim();
            if(line.isEmpty()) return;

            String[] parts = line.split("\\s+", 2);
            String docID = parts[0];
            String content = parts.length > 1 ? parts[1] : "";

            String[] words = content.split("\\s+");

            // Generate shingles of length k
            for (int i = 0; i <= words.length - k; i++) {
                StringBuilder shingle = new StringBuilder();
                for (int j = 0; j < k; j++) {
                    shingle.append(words[i + j]);
                    if (j < k - 1) shingle.append("_");
                }
                context.write(new Text(shingle.toString()), new Text(docID));
            }
        }
    }

    // -----------------------
    //       REDUCER
    // -----------------------
    public static class ShingleReducer extends Reducer<Text, Text, Text, Text> {

        private Set<String> documents = new TreeSet<>();

        @Override
        protected void setup(Context context) {
            // Collect doc IDs for matrix alignment
        }

        @Override
        public void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {

            List<String> docsContainingShingle = new ArrayList<>();

            for (Text val : values) {
                docsContainingShingle.add(val.toString());
                documents.add(val.toString());
            }

            // Build row: shingle → doc presence (1/0)
            StringBuilder row = new StringBuilder();
            for (String doc : documents) {
                row.append(docsContainingShingle.contains(doc) ? "1 " : "0 ");
            }

            context.write(key, new Text(row.toString().trim()));
        }
    }

    // -----------------------
    //       DRIVER
    // -----------------------
    @Override
    public int run(String[] args) throws Exception {

        if (args.length < 3) {
            System.err.println("Usage: <input> <output> <k>");
            return -1;
        }

        Configuration conf = getConf();
        conf.setInt("kValue", Integer.parseInt(args[2]));

        Job job = Job.getInstance(conf, "Shingle Matrix Generator");
        job.setJarByClass(ShingleMatrix.class);

        job.setMapperClass(ShingleMapper.class);
        job.setReducerClass(ShingleReducer.class);

        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(Text.class);

        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));

        return job.waitForCompletion(true) ? 0 : 1;
    }

    public static void main(String[] args) throws Exception {
        int exitCode = ToolRunner.run(new ShingleMatrix(), args);
        System.exit(exitCode);
    }
}
