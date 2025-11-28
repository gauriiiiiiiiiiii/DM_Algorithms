import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.net.URI;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FSDataInputStream;
import org.apache.hadoop.fs.FSDataOutputStream;
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;

public class HDFSExample {

    public static void main(String[] args) throws Exception {

        // HDFS URI
        String hdfsUri = "hdfs://localhost:9000";

        // Hadoop configuration
        Configuration conf = new Configuration();
        conf.set("fs.defaultFS", hdfsUri);

        // Set HDFS user
        FileSystem fs = FileSystem.get(new URI(hdfsUri), conf, "hadoop");

        // ------------------------------
        // 1. CREATE HDFS DIRECTORY
        // ------------------------------
        Path dirPath = new Path("/mydata");
        if (!fs.exists(dirPath)) {
            fs.mkdirs(dirPath);
            System.out.println("Directory created: /mydata");
        }

        // ------------------------------
        // 2. WRITE DATA TO HDFS FILE
        // ------------------------------
        Path filePath = new Path("/mydata/sample.txt");

        FSDataOutputStream output = fs.create(filePath, true);
        output.writeUTF("This is a sample file stored in HDFS.\nHello Hadoop!");
        output.close();
        System.out.println("File written to HDFS: /mydata/sample.txt");

        // ------------------------------
        // 3. READ DATA FROM HDFS FILE
        // ------------------------------
        FSDataInputStream input = fs.open(filePath);
        BufferedReader br = new BufferedReader(new InputStreamReader(input));

        System.out.println("\n--- Reading File Content ---");
        String line;
        while ((line = br.readLine()) != null) {
            System.out.println(line);
        }
        br.close();

        // ------------------------------
        // 4. LIST FILES IN DIRECTORY
        // ------------------------------
        System.out.println("\n--- List of files in /mydata/ ---");
        FileStatus[] files = fs.listStatus(dirPath);
        for (FileStatus status : files) {
            System.out.println(status.getPath().toString());
        }

        // ------------------------------
        // 5. DELETE FILE FROM HDFS
        // ------------------------------
        if (fs.exists(filePath)) {
            fs.delete(filePath, false);
            System.out.println("\nDeleted file: /mydata/sample.txt");
        }

        fs.close();
    }
}
